"""Small REAL training run to verify the pipeline on a CPU laptop.

This script trains (unlike smoke_check.py). All outputs are isolated beneath
runs/local_verify/<timestamp>. These are debugging results, not benchmark scores.
"""
import argparse
import copy
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--train-images", type=int, default=16)
    parser.add_argument("--val-images", type=int, default=4)
    parser.add_argument("--test-images", type=int, default=4)
    parser.add_argument("--output", help="New output directory; default timestamp")
    args = parser.parse_args()
    if min(args.threads, args.train_images, args.val_images, args.test_images) < 1 or args.imgsz < 64:
        parser.error("Positive counts/threads and imgsz>=64 required")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    import psutil
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils
    from citrus.common import ROOT, digest, label_path, path, read_json, write_json
    from citrus.data import dataset_stats, link_or_copy, tile_dataset, write_data_yaml
    from citrus.evaluate import evaluate
    from citrus.experiment import check_dataset, collect_results, environment_report, pretrained, yaml_file
    from citrus.inference import run_predictions
    from citrus.trainer import AFSSDetectionTrainer
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    # select_device resets threads to this module constant; set it for this process only.
    torch_utils.NUM_THREADS = args.threads
    output = path(args.output) if args.output else ROOT / "runs/local_verify" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.perf_counter()
    memory = psutil.virtual_memory()
    summary = dict(purpose="real-data pipeline verification, NOT benchmark results", status="running",
                   config=vars(args), output=str(output), environment=environment_report(),
                   hardware=dict(physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(),
                                 total_ram_gib=memory.total/2**30, available_ram_gib=memory.available/2**30),
                   runs=[])
    write_json(output / "summary.json", summary)
    process = psutil.Process()
    peak_rss = [process.memory_info().rss]

    def sample_memory(trainer):
        peak_rss[0] = max(peak_rss[0], process.memory_info().rss)

    try:
        original = ROOT / "datasets/citdet"
        source_manifest = read_json(original / "manifest.json")
        small = output / "data/full"
        records = []
        for split, count in (("train", args.train_images), ("val", args.val_images), ("test", args.test_images)):
            pool = [r for r in source_manifest["images"] if r["split"] == split]
            if count > len(pool):
                raise ValueError(f"Only {len(pool)} images available in {split}")
            chosen = random.Random(42).sample(sorted(pool, key=lambda r: r["key"]), count)
            for record in chosen:
                image = original / record["image"]
                target = small / record["image"]
                target.parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(image, target)
                target_label = label_path(target)
                target_label.parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(label_path(image), target_label)
                records.append(copy.deepcopy(record))
        small_manifest = copy.deepcopy(source_manifest)
        small_manifest.update(images=records, source_manifest_sha256=digest(original / "manifest.json"),
                              verification_subset=True)
        write_json(small / "manifest.json", small_manifest)
        write_data_yaml(small / "dataset.yaml", small)
        summary["subset"] = check_dataset(small / "dataset.yaml")
        dataset_stats(small / "dataset.yaml", output / "data_stats", samples=1)
        tile_dataset(small / "dataset.yaml", output / "data/tiled")
        tiled = output / "data/tiled"
        summary["tiled_subset"] = check_dataset(tiled / "dataset.yaml")
        afss = yaml_file("config/afss.yaml")
        afss.update(warmup_epochs=1, update_interval=1)
        write_json(tiled / "afss_config.json", afss)
        summary["afss_debug_overrides"] = afss
        common = yaml_file("config/train.yaml")
        common.update(imgsz=args.imgsz, batch=2, nbs=2, workers=0, device="cpu", warmup_epochs=0.,
                      patience=10, project=str(output / "train"), save_period=1, verbose=False,
                      model=str(pretrained("n")))
        for name, dataset, epochs, strategy in (("baseline", small, 2, None), ("tiled_afss", tiled, 3, AFSSDetectionTrainer)):
            print(f"\n=== REAL PIPELINE CHECK: {name}, {epochs} epochs ===", flush=True)
            settings = dict(common, data=str(dataset / "dataset.yaml"), epochs=epochs, name=name)
            write_json(output / f"{name}_settings.json", settings)
            model = YOLO(str(pretrained("n")))
            model.add_callback("on_train_batch_end", sample_memory)
            model.add_callback("on_fit_epoch_end", sample_memory)
            run_started = time.perf_counter()
            model.train(**settings, **({"trainer": strategy} if strategy else {}))
            trained = output / "train" / name
            weights = trained / "weights/best.pt"
            assert weights.is_file() and (trained / "weights/last.pt").is_file()
            run_summary = dict(name=name, epochs=epochs, training_seconds=time.perf_counter()-run_started,
                               best=str(weights), best_sha256=digest(weights))
            # Evaluate both models against the SAME original-image ground truth.
            mode = "sliding" if strategy else "full"
            validation = output / "eval/val" / name
            val_report = evaluate(weights, small / "dataset.yaml", validation, split="val", calibrate=True,
                                  mode=mode, imgsz=args.imgsz, device="cpu", previews=2)
            test = output / "eval/test" / name
            test_report = evaluate(weights, small / "dataset.yaml", test, split="test",
                                   threshold_file=validation / "threshold.json", mode=mode,
                                   imgsz=args.imgsz, device="cpu", previews=2)
            threshold = val_report["confidence"]
            run_predictions(weights, small / "images/test", output / "predict" / name, confidence=threshold,
                            mode=mode, imgsz=args.imgsz, device="cpu")
            if strategy:
                logs = sorted((trained / "afss").glob("epoch_*.json"))
                assert len(logs) == epochs
                states = sorted((trained / "afss").glob("state_epoch_*.json"))
                assert len(states) == epochs
                run_summary["afss_epochs"] = [read_json(f) for f in logs]
                run_summary["afss_state_files"] = [str(f) for f in states]
            run_summary.update(validation_rows=val_report["rows"], test_rows=test_report["rows"], threshold=threshold)
            summary["runs"].append(run_summary)
            write_json(output / "summary.json", summary)
            del model
        collect_results(output / "eval/test", output / "comparison.csv")
        summary.update(status="passed", total_seconds=time.perf_counter()-started,
                       observed_peak_process_rss_gib=peak_rss[0]/2**30,
                       final_available_ram_gib=psutil.virtual_memory().available/2**30)
        write_json(output / "summary.json", summary)
        print(f"\nPASS: real training, AFSS, calibration, test, prediction and CSV verified: {output}", flush=True)
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}", total_seconds=time.perf_counter()-started,
                       observed_peak_process_rss_gib=peak_rss[0]/2**30)
        write_json(output / "summary.json", summary)
        raise


if __name__ == "__main__":
    main()
