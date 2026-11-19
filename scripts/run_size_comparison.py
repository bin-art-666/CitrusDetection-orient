"""Run the YOLO26n/s/m size comparison serially, then evaluate each test split.

Training three detection models simultaneously does not fit in 16 GB of VRAM
(YOLO26m alone needs close to the full card at imgsz=1280), so this script keeps
them strictly sequential and lets each model own the whole GPU.

For every model it does: train -> calibrate the display threshold on val ->
independent test evaluation -> collect metrics. Individual steps are skipped
when their output already exists, so the script can be re-run after an
interruption without redoing finished work.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# Profiles differ only in batch: m is halved so it fits the 16 GB card at
# imgsz=1280, while nbs stays 32 to keep the effective batch equal.
MODELS = [
    dict(name="yolo26n_baseline", profile="config/train_gpu.yaml"),
    dict(name="yolo26s_baseline", profile="config/train_gpu50.yaml"),
    dict(name="yolo26m_baseline", profile="config/train_gpu50m.yaml"),
]


def run(cmd, log_file):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n$ {' '.join(cmd)}", flush=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(f"\n\n===== {' '.join(cmd)} =====\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True)
    current = " ".join(cmd)
    for i, arg in enumerate(cmd):
        if arg == "--output":  # report the directory the step actually wrote
            current = f"{' '.join(cmd[:i])} -> {cmd[i + 1]}"
    print(f"   exit {proc.returncode}: {current}", flush=True)
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-training", action="store_true", help="Only run evaluation on existing weights")
    parser.add_argument("--models", nargs="+", default=[m["name"] for m in MODELS], help="Subset of experiment names")
    args = parser.parse_args()

    log = ROOT / "runs" / "triple_models.log"
    started = time.perf_counter()
    summary = []

    for spec in MODELS:
        name = spec["name"]
        if name not in args.models:
            continue
        weights = ROOT / "runs" / "train" / name / "weights" / "best.pt"
        print(f"\n{'=' * 70}\n### {name}\n{'=' * 70}", flush=True)

        if not args.skip_training and not weights.is_file():
            code = run([PY, "main.py", "train", "--experiment", name, "--profile", spec["profile"]], log)
            if code != 0:
                print(f"!! training failed for {name}; continuing to next model", flush=True)
                summary.append((name, "train_failed", None))
                continue
        else:
            print(f"   weights present, skipping training: {weights}", flush=True)

        if not weights.is_file():
            summary.append((name, "no_weights", None))
            continue

        tag = name.replace("_baseline", "")
        val_dir = ROOT / "runs" / "eval" / "val" / f"{name}_val"
        test_dir = ROOT / "runs" / "eval" / "test" / f"{name}_test"

        if not (val_dir / "threshold.json").exists():
            run([PY, "main.py", "evaluate", "--weights", str(weights),
                 "--data", "config/citrus.yaml", "--split", "val", "--calibrate",
                 "--imgsz", "1280", "--device", "0", "--output", str(val_dir)], log)
        else:
            print(f"   validation already calibrated: {val_dir}", flush=True)

        if (val_dir / "threshold.json").exists() and not (test_dir / "metrics.json").exists():
            run([PY, "main.py", "evaluate", "--weights", str(weights),
                 "--data", "config/citrus.yaml", "--split", "test",
                 "--threshold-file", str(val_dir / "threshold.json"),
                 "--imgsz", "1280", "--device", "0", "--output", str(test_dir)], log)
        elif (test_dir / "metrics.json").exists():
            print(f"   test report already exists: {test_dir}", flush=True)

        status = "passed" if (test_dir / "metrics.json").exists() else "eval_incomplete"
        summary.append((name, status, test_dir if status == "passed" else None))
        print(f"   {tag}: {status}", flush=True)

    print(f"\n{'=' * 70}\n### SUMMARY ({time.perf_counter() - started:.0f}s)\n{'=' * 70}")
    for name, status, path in summary:
        print(f"{name:22s} {status:16s} {path or ''}")
    print(f"\nLog: {log}")


if __name__ == "__main__":
    main()
