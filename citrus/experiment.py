"""Experiment registry, dry-run plans, explicit training and result collection."""
from __future__ import annotations

import importlib
import json
import platform
import sys
import time
from pathlib import Path

from .common import ROOT, dataset_root, digest, label_path, load_data, path, read_json, read_labels, split_images, write_csv, write_json


def yaml_file(filename):
    import yaml
    return yaml.safe_load(path(filename).read_text(encoding="utf-8-sig"))


def environment_report():
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), packages={})
    for name in ("torch", "torchvision", "ultralytics", "numpy", "PIL", "yaml", "matplotlib", "cv2"):
        try:
            module = importlib.import_module(name)
            result["packages"][name] = getattr(module, "__version__", "installed")
            if name == "torch":
                result["cuda_available"] = module.cuda.is_available()
                result["gpu"] = module.cuda.get_device_name(0) if module.cuda.is_available() else None
        except Exception as exc:
            result["packages"][name] = {"error": str(exc)}
    return result


def check_dataset(data_file):
    from PIL import Image
    root = dataset_root(data_file)
    manifest = read_json(root / "manifest.json")
    by_image = {r["image"]: r for r in manifest["images"]}
    if len(by_image) != len(manifest["images"]):
        raise ValueError("Duplicate manifest entry")
    tree_groups, parents, file_hashes, counts = {}, {}, {}, {}
    actual = set()
    for split in ("train", "val", "test"):
        images = split_images(data_file, split)
        tree_groups[split], parents[split], file_hashes[split] = set(), set(), set()
        box_count = 0
        for filename in images:
            relative = filename.relative_to(root).as_posix()
            actual.add(relative)
            record = by_image[relative]
            if record["split"] != split:
                raise ValueError("Manifest/split mismatch")
            with Image.open(filename) as image:
                if list(image.size) != [record["width"], record["height"]]:
                    raise ValueError(f"Dimension mismatch: {filename}")
                labels = read_labels(label_path(filename), *image.size)
            if len(labels) != record["boxes"]:
                raise ValueError(f"Label count mismatch: {filename}")
            if digest(label_path(filename)) != record["label_sha256"]:
                raise ValueError(f"Labels changed since preparation: {filename}")
            box_count += len(labels)
            tree_groups[split].add(record["tree_id"])
            parents[split].add(record.get("parent", record["key"]))
            if "sha256" in record:
                actual_hash = digest(filename)
                if actual_hash != record["sha256"]:
                    raise ValueError(f"Image changed since preparation: {filename}")
                file_hashes[split].add(actual_hash)
        label_files = set((root / "labels" / split).rglob("*.txt"))
        if label_files != {label_path(p) for p in images}:
            raise ValueError(f"Orphan/missing labels in {split}")
        counts[split] = dict(images=len(images), boxes=box_count)
    if actual != set(by_image):
        raise ValueError("Manifest contains missing images")
    if tree_groups["train"] & tree_groups["val"]:
        raise ValueError("Tree leakage between train and validation")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if parents[a] & parents[b] or file_hashes[a] & file_hashes[b]:
            raise ValueError(f"Image/parent leakage: {a}/{b}")
    if manifest["unit"] == "tile":
        original = Path(manifest["original_root"]) / "manifest.json"
        if digest(original) != manifest["original_manifest_sha256"]:
            raise ValueError("Original dataset changed after tiling")
    return dict(root=str(root), unit=manifest["unit"], splits=counts,
                official_tree_overlap=len(manifest.get("official_tree_overlap", [])))


def pretrained(scale):
    for candidate in (ROOT / "models" / "pretrained" / f"yolo26{scale}.pt",
                      ROOT / "scripts" / f"yolo26{scale}.pt", ROOT / f"yolo26{scale}.pt"):
        if candidate.is_file():
            return candidate
    return ROOT / "models" / "pretrained" / f"yolo26{scale}.pt"


def fetch_weights(scales):
    import shutil
    from ultralytics.utils.downloads import attempt_download_asset
    folder = ROOT / "models" / "pretrained"
    folder.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        destination = folder / f"yolo26{scale}.pt"
        source = pretrained(scale)
        if source.is_file() and source != destination:
            shutil.copy2(source, destination)
        elif not destination.exists():
            attempt_download_asset(str(destination))
        if not destination.is_file():
            raise FileNotFoundError(f"Download did not produce {destination}")
        print(f"{destination} sha256={digest(destination)}")


def resolve_experiment(name, base_scale=None):
    registry = yaml_file("config/experiments.yaml")
    if name not in registry:
        raise ValueError(f"Unknown experiment {name}; choices: {', '.join(registry)}")
    experiment = dict(registry[name])
    if experiment["scale"] == "best":
        if base_scale:
            experiment["scale"] = base_scale
            experiment["selection"] = "explicit --base-scale (must justify using validation)"
        else:
            selection = read_json(ROOT / "runs" / "selection.json")
            experiment["scale"] = selection["scale"]
            experiment["selection"] = selection
    scale = experiment["scale"]
    experiment["name"] = f"yolo26{scale}_{experiment['suffix']}"
    experiment["data"] = f"config/citrus{'_tiled' if experiment['dataset'] == 'tiled' else ''}.yaml"
    experiment["weights"] = str(pretrained(scale))
    return experiment


def train_plan(name, base_scale=None, device=None, profile=None):
    experiment = resolve_experiment(name, base_scale)
    options = yaml_file("config/train.yaml")
    overrides = yaml_file(profile) if profile else {}
    cpu_threads = overrides.pop("cpu_threads", None)
    if cpu_threads is not None and (not isinstance(cpu_threads, int) or cpu_threads < 1):
        raise ValueError("cpu_threads must be a positive integer")
    options.update(overrides)
    if device is not None:
        options["device"] = device
    options.update(model=experiment["weights"], data=str(dataset_root(experiment["data"]) / "dataset.yaml"),
                   project=str(ROOT / "runs" / "train"), name=experiment["name"], exist_ok=False)
    issues = []
    if not Path(options["model"]).is_file():
        issues.append("Pretrained weights missing: run python main.py fetch-weights")
    if not Path(options["data"]).is_file():
        issues.append("Dataset missing: run import-data/prepare/tile")
    return dict(experiment=experiment, options=options, readiness_issues=issues,
                profile=str(path(profile)) if profile else None, cpu_threads=cpu_threads,
                afss=yaml_file("config/afss.yaml") if experiment["strategy"] == "afss" else None)


def train(name, base_scale=None, device=None, dry_run=False, resume=None, profile=None):
    plan = train_plan(name, base_scale, device, profile)
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan
    if plan["readiness_issues"]:
        raise ValueError("; ".join(plan["readiness_issues"]))
    check_dataset(plan["experiment"]["data"])
    output = path(plan["options"]["project"]) / plan["options"]["name"]
    if output.exists() and not resume:
        raise FileExistsError(f"Will not overwrite run {output}; use --resume or choose a new run")
    if resume:
        checkpoint = path(resume)
        if checkpoint.resolve() != (output / "weights" / "last.pt").resolve():
            raise ValueError("Resume checkpoint must be this experiment's weights/last.pt")
        previous = read_json(output / "experiment.json")
        # Ensure the checkpoint is not accidentally resumed into a different ablation.
        if previous["plan"] != plan:
            raise ValueError("Resume experiment/config changed; restore the original configuration")
    if plan["afss"]:
        write_json(dataset_root(plan["experiment"]["data"]) / "afss_config.json", plan["afss"])
    output.mkdir(parents=True, exist_ok=True)
    # Ultralytics increment_path checks this directory: use exist_ok after our own refusal above.
    options = dict(plan["options"], exist_ok=True)
    if plan["cpu_threads"]:
        import os
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(plan["cpu_threads"])
    metadata = dict(plan=plan, environment=environment_report(),
                    data_manifest_sha256=digest(dataset_root(plan["experiment"]["data"]) / "manifest.json"),
                    pretrained_sha256=digest(options["model"]))
    if resume:
        if previous["data_manifest_sha256"] != metadata["data_manifest_sha256"]:
            raise ValueError("Cannot resume after changing the dataset")
        options["resume"] = str(checkpoint)
    else:
        write_json(output / "experiment.json", metadata)
    from ultralytics import YOLO
    if plan["cpu_threads"]:
        import torch
        from ultralytics.utils import torch_utils
        torch.set_num_threads(plan["cpu_threads"])
        torch_utils.NUM_THREADS = plan["cpu_threads"]
    model = YOLO(str(checkpoint) if resume else options["model"])
    kwargs = {}
    if plan["experiment"]["strategy"] == "afss":
        from .trainer import AFSSDetectionTrainer
        kwargs["trainer"] = AFSSDetectionTrainer
    started = time.perf_counter()
    previous_history = read_json(output / "epoch_history.json") if resume and (output / "epoch_history.json").exists() else []
    elapsed_offset = previous_history[-1]["elapsed_seconds"] if previous_history else 0.
    peak_rss = [int(max((r.get("observed_peak_process_rss_gib", 0) for r in previous_history), default=0)*2**30)]
    def record_memory(trainer):
        import psutil
        peak_rss[0] = max(peak_rss[0], psutil.Process().memory_info().rss)

    def record_progress(trainer):
        import math
        import csv
        # Ultralytics final_eval emits this callback at a synthetic epoch+1.
        # Only record epochs actually present in the training results CSV.
        if trainer.csv.exists():
            with trainer.csv.open(encoding="utf-8-sig") as f:
                actual_rows = list(csv.DictReader(f))
            if actual_rows and int(actual_rows[-1]["epoch"]) != trainer.epoch+1:
                return
        record_memory(trainer)
        metrics = {k: float(v) if math.isfinite(float(v)) else None for k, v in trainer.metrics.items()}
        control_file = output / "control.json"
        control = read_json(control_file) if control_file.exists() else {}
        stop_after = control.get("stop_after_epoch")
        if stop_after is not None:
            if not isinstance(stop_after, int) or stop_after < 1:
                raise ValueError("stop_after_epoch must be a positive integer")
            if trainer.epoch+1 >= stop_after:
                trainer.stop = True  # checkpoint has already been saved; stock loop then final-evaluates normally
        row = dict(epoch=trainer.epoch+1, target_epochs=trainer.epochs, effective_stop_epoch=stop_after,
                   elapsed_seconds=elapsed_offset+time.perf_counter()-started,
                   observed_peak_process_rss_gib=peak_rss[0]/2**30, metrics=metrics)
        write_json(output / "progress.json", row)
        history_file = output / "epoch_history.json"
        history = read_json(history_file) if history_file.exists() else []
        history = [r for r in history if r["epoch"] < row["epoch"]]
        write_json(history_file, history+[row])
    model.add_callback("on_train_batch_end", record_memory)
    model.add_callback("on_fit_epoch_end", record_progress)
    model.train(**options, **kwargs)
    write_json(output / "runtime.json", dict(wall_seconds=elapsed_offset+time.perf_counter()-started,
               completed_epochs=model.trainer.epoch+1,
               user_stop_control=read_json(output / "control.json") if (output / "control.json").exists() else None,
               observed_peak_process_rss_gib=peak_rss[0]/2**30,
               includes="training, validation, AFSS scoring when enabled, final evaluation and plots"))
    return output


def select_best(evaluation_root="runs/eval", output="runs/selection.json"):
    candidates = []
    for scale in ("n", "s", "m"):
        file = path(evaluation_root) / f"yolo26{scale}_baseline_val" / "metrics.json"
        report = read_json(file)
        meta = report["metadata"]
        if (meta["split"], meta["unit"], meta["mode"]) != ("val", "original_image", "full"):
            raise ValueError("Select the baseline using full-image validation results only")
        weight = ROOT / "runs" / "train" / f"yolo26{scale}_baseline" / "weights" / "best.pt"
        if digest(weight) != meta["weights_sha256"]:
            raise ValueError("Validation report/weights mismatch")
        candidates.append(dict(scale=scale, map50_95=report["rows"][-1]["map50_95"],
                               manifest_sha256=meta["manifest_sha256"], weights=str(weight)))
    if len({c["manifest_sha256"] for c in candidates}) != 1:
        raise ValueError("Baseline datasets differ")
    best = max(candidates, key=lambda c: c["map50_95"])
    write_json(path(output), dict(**best, selected_on="val", candidates=candidates))
    print(json.dumps(best, indent=2))


def collect_results(evaluation_root="runs/eval", output="runs/report/experiment_comparison.csv"):
    rows, signatures = [], set()
    for file in sorted(path(evaluation_root).rglob("metrics.json")):
        report = read_json(file)
        meta = report["metadata"]
        signatures.add((meta["split"], meta["unit"], meta["manifest_sha256"], meta["ap_protocol"] if "ap_protocol" in meta else report["ap_protocol"]))
        for row in report["rows"]:
            rows.append(dict(experiment=file.parent.name, split=meta["split"], unit=meta["unit"],
                             mode=meta["mode"], confidence=report["confidence"], **row))
    if not rows:
        raise ValueError("No real evaluation reports found; no placeholder metrics are generated")
    # Prevent a single headline comparison mixing validation/test or full/fragment GT.
    if len(signatures) != 1:
        raise ValueError("Mixed evaluation protocols; collect a directory containing one split/GT unit/dataset only")
    write_csv(path(output), rows)
    print(f"Collected actual results: {path(output)}")
