"""CLI entry points. Importing this module never starts training or downloads."""
from __future__ import annotations

import argparse
import json
import sys


def parser():
    p = argparse.ArgumentParser(description="CitDet YOLO26 pipeline (training is explicit)")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("import-data", help="Copy/extract official source into the project")
    q.add_argument("--source", required=True)
    q.add_argument("--output", default="datasets/raw/UTA_CSE_Dataset")
    q = sub.add_parser("prepare", help="COCO -> YOLO, with tree-grouped validation")
    q.add_argument("--raw", default="datasets/raw/UTA_CSE_Dataset")
    q.add_argument("--output", default="datasets/citdet")
    q.add_argument("--val-fraction", type=float, default=.2)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--groups", help="Optional JSON filename -> tree ID map")
    q = sub.add_parser("stats")
    q.add_argument("--data", default="config/citrus.yaml")
    q.add_argument("--output", default="runs/data_stats/full")
    q.add_argument("--samples", type=int, default=6)
    q = sub.add_parser("tile")
    q.add_argument("--data", default="config/citrus.yaml")
    q.add_argument("--output", default="datasets/citdet_tiled")
    q.add_argument("--grid", type=int, default=3)
    q = sub.add_parser("check", help="Environment and optional dataset audit; no training")
    q.add_argument("--data")
    q.add_argument("--output", default="runs/preflight.json")
    q = sub.add_parser("fetch-weights", help="Explicit pretrained asset download; no training")
    q.add_argument("--scales", nargs="+", choices=["n", "s", "m"], default=["n", "s", "m"])
    q = sub.add_parser("train")
    q.add_argument("--experiment", default="yolo26n_baseline")
    q.add_argument("--base-scale", choices=["n", "s", "m"])
    q.add_argument("--device")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--resume", help="This run's last.pt (plus AFSS sidecar states when applicable)")
    q.add_argument("--profile", help="YAML overrides, e.g. config/train_cpu.yaml")
    q = sub.add_parser("plan", help="Print all six experiment configs; never train")
    q.add_argument("--base-scale", choices=["n", "s", "m"], default="n")
    q = sub.add_parser("evaluate")
    q.add_argument("--weights", required=True)
    q.add_argument("--data", default="config/citrus.yaml")
    q.add_argument("--output", required=True)
    q.add_argument("--split", choices=["val", "test"], default="val")
    q.add_argument("--calibrate", action="store_true")
    q.add_argument("--threshold-file")
    q.add_argument("--mode", choices=["full", "sliding"], default="full")
    q.add_argument("--grid", type=int, default=3)
    q.add_argument("--overlap", type=float, default=.2)
    q.add_argument("--imgsz", type=int, default=640)
    q.add_argument("--device", default="cpu")
    q.add_argument("--previews", type=int, default=6)
    q = sub.add_parser("predict")
    q.add_argument("--weights", required=True)
    q.add_argument("--source", required=True)
    q.add_argument("--output", default="runs/predict/citdet")
    q.add_argument("--conf", type=float, default=.25)
    q.add_argument("--mode", choices=["full", "sliding"], default="full")
    q.add_argument("--grid", type=int, default=3)
    q.add_argument("--overlap", type=float, default=.2)
    q.add_argument("--imgsz", type=int, default=640)
    q.add_argument("--device", default="cpu")
    q = sub.add_parser("select-best")
    q.add_argument("--root", default="runs/eval")
    q.add_argument("--output", default="runs/selection.json")
    q = sub.add_parser("collect")
    q.add_argument("--root", required=True)
    q.add_argument("--output", default="runs/report/experiment_comparison.csv")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    from .common import path, write_json
    from . import data, experiment
    command = args.command
    if command == "import-data":
        data.import_data(args.source, args.output)
    elif command == "prepare":
        data.prepare(args.raw, args.output, args.val_fraction, args.seed, args.groups)
    elif command == "stats":
        data.dataset_stats(args.data, args.output, args.samples)
    elif command == "tile":
        data.tile_dataset(args.data, args.output, args.grid)
    elif command == "check":
        report = experiment.environment_report()
        if args.data:
            report["dataset"] = experiment.check_dataset(args.data)
        write_json(path(args.output), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if any(isinstance(v, dict) and "error" in v for v in report["packages"].values()):
            raise RuntimeError("Missing/broken dependencies; inspect preflight.json")
    elif command == "fetch-weights":
        experiment.fetch_weights(args.scales)
    elif command == "train":
        experiment.train(args.experiment, args.base_scale, args.device, args.dry_run, args.resume, args.profile)
    elif command == "plan":
        plans = [experiment.train_plan(name, args.base_scale) for name in experiment.yaml_file("config/experiments.yaml")]
        print(json.dumps(plans, ensure_ascii=False, indent=2))
    elif command == "evaluate":
        from .evaluate import evaluate
        evaluate(args.weights, args.data, args.output, args.split, args.calibrate, args.threshold_file,
                 args.mode, args.grid, args.overlap, args.imgsz, args.device, args.previews)
    elif command == "predict":
        from .inference import run_predictions
        run_predictions(args.weights, args.source, args.output, args.conf, args.mode,
                        args.grid, args.overlap, args.imgsz, args.device)
    elif command == "select-best":
        experiment.select_best(args.root, args.output)
    elif command == "collect":
        experiment.collect_results(args.root, args.output)


def entry(argv=None):
    try:
        main(argv)
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
