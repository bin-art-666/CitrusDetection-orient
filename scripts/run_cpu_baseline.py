"""Train the formal full-data YOLO26n CPU baseline, then evaluate and export."""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from citrus.common import ROOT, digest, read_json, write_json
    from citrus.experiment import collect_results, train, train_plan
    from citrus.evaluate import evaluate
    from citrus.inference import run_predictions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training or continue completed export")
    args = parser.parse_args()
    profile = "config/train_cpu.yaml"
    output = ROOT / "runs/train/yolo26n_baseline"
    export = ROOT / "runs/report/yolo26n_cpu_full"
    state_file = export / "summary.json"
    if state_file.exists() and not args.resume:
        raise FileExistsError(f"Run exists: {state_file}; use --resume")
    plan = train_plan("yolo26n_baseline", profile=profile)
    state = read_json(state_file) if state_file.exists() else dict(
        status="training", experiment="yolo26n_baseline", profile=plan,
        data_split="367 train, 93 validation, 119 official test; no subsampling",
        official_tree_overlap=61, completed_stages=[])
    export.mkdir(parents=True, exist_ok=True)
    write_json(state_file, state)
    started = time.perf_counter()
    try:
        if not (output / "runtime.json").exists():
            checkpoint = str(output / "weights/last.pt") if args.resume and (output / "weights/last.pt").exists() else None
            train("yolo26n_baseline", resume=checkpoint, profile=profile)
        state.update(status="validation", training=read_json(output / "runtime.json"))
        state["completed_stages"] = ["training"]
        weights = output / "weights/best.pt"
        state.update(weights=str(weights), weights_sha256=digest(weights))
        write_json(state_file, state)
        val_dir = ROOT / "runs/eval/val/yolo26n_baseline_val"
        if not (val_dir / "metrics.json").exists():
            evaluate(weights, "config/citrus.yaml", val_dir, split="val", calibrate=True,
                     imgsz=320, device="cpu", previews=8)
        val = read_json(val_dir / "metrics.json")
        threshold_file = val_dir / "threshold.json"
        if val["metadata"]["weights_sha256"] != digest(weights):
            raise ValueError("Existing validation output belongs to different weights")
        state.update(status="test", validation_rows=val["rows"], threshold=read_json(threshold_file)["confidence"])
        state["completed_stages"].append("validation_calibration")
        write_json(state_file, state)
        test_dir = ROOT / "runs/eval/test/yolo26n_baseline_test"
        if not (test_dir / "metrics.json").exists():
            evaluate(weights, "config/citrus.yaml", test_dir, split="test", threshold_file=threshold_file,
                     imgsz=320, device="cpu", previews=12)
        test = read_json(test_dir / "metrics.json")
        if test["metadata"]["weights_sha256"] != digest(weights):
            raise ValueError("Existing test output belongs to different weights")
        state.update(status="prediction", test_rows=test["rows"])
        state["completed_stages"].append("independent_test")
        write_json(state_file, state)
        predictions = ROOT / "runs/predict/yolo26n_baseline_test"
        if not (predictions / "counts.csv").exists():
            run_predictions(weights, ROOT / "datasets/citdet/images/test", predictions,
                            confidence=state["threshold"], imgsz=320, device="cpu")
        state["completed_stages"].append("prediction_and_counts")
        collect_results(test_dir, export / "table2_yolo26n.csv")
        for filename in ("metrics.json", "metrics.csv", "PR_curve.png", "F1_curve.png", "confusion_matrix.png"):
            shutil.copy2(test_dir / filename, export / filename)
        shutil.copy2(ROOT / "datasets/citdet/official_statistics.csv", export / "table1_dataset.csv")
        shutil.copy2(output / "results.png", export / "training_results.png")
        shutil.copy2(predictions / "counts.csv", export / "counts.csv")
        state["completed_stages"].append("report_export")
        state.update(status="passed", invocation_seconds=time.perf_counter()-started,
                     report_directory=str(export), prediction_directory=str(predictions))
        write_json(state_file, state)
        print(f"PASS: formal YOLO26n training and export complete: {export}", flush=True)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}", invocation_seconds=time.perf_counter()-started)
        write_json(state_file, state)
        raise


if __name__ == "__main__":
    main()
