"""Collect the three baseline test reports into the report's table-3 layout.

Reads runs/eval/test/yolo26*_baseline_test/metrics.json and prints (and writes)
one row per model per class in the order the course template expects:
Tree / Ground / All.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "report" / "table3_size_comparison.csv"

MODELS = [
    ("YOLO26n", "yolo26n_baseline_test"),
    ("YOLO26s", "yolo26s_baseline_test"),
    ("YOLO26m", "yolo26m_baseline_test"),
]
LABELS = {"fruit_on_tree": "Tree", "fruit_on_ground": "Ground", "all": "All"}


def classify(row):
    """Map a metrics row to the template's Tree/Ground/All labels.

    The aggregate row carries a descriptive category string and class_id "all"
    rather than the literal key "all", so match on either field.
    """
    if row.get("class_id") == "all" or str(row.get("category", "")).startswith("All"):
        return "All"
    return LABELS.get(row.get("category"), row.get("category"))


def load(directory):
    path = ROOT / "runs" / "eval" / "test" / directory / "metrics.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def main():
    rows, missing = [], []
    for model, directory in MODELS:
        report = load(directory)
        if report is None:
            missing.append(model)
            continue
        by_name = {classify(r): r for r in report["rows"]}
        for label in ("Tree", "Ground", "All"):
            r = by_name.get(label)
            if r is None:
                continue
            rows.append(dict(
                model=model, cls=label,
                precision=round(r["precision"], 4),
                recall=round(r["recall"], 4),
                f1=round(r["f1"], 4),
                map50=round(r["map50"], 4),
                map50_95=round(r["map50_95"], 4),
                confidence=report.get("confidence"),
                imgsz=report["metadata"].get("imgsz"),
                split=report["metadata"].get("split"),
            ))

    header = ["model", "cls", "precision", "recall", "f1", "map50", "map50_95", "confidence", "imgsz", "split"]
    width = f"{'model':10s} {'cls':8s} {'P':>7s} {'R':>7s} {'F1':>7s} {'mAP50':>7s} {'mAP50-95':>9s}"
    print(width)
    print("-" * len(width))
    for r in rows:
        print(f"{r['model']:10s} {r['cls']:8s} {r['precision']:7.4f} {r['recall']:7.4f} "
              f"{r['f1']:7.4f} {r['map50']:7.4f} {r['map50_95']:9.4f}")

    if rows:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {OUT}")

    if missing:
        print(f"\nStill missing: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
