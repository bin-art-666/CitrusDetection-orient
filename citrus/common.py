"""Shared paths, serialization and label validation (no model imports)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "fruit_on_tree", 1: "fruit_on_ground"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def path(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def read_json(filename):
    return json.loads(Path(filename).read_text(encoding="utf-8-sig"))


def write_json(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temp = filename.with_suffix(filename.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(filename)


def write_csv(filename, rows, fields=None):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(filename):
    h = hashlib.sha256()
    with Path(filename).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(filename):
    import yaml
    config_file = path(filename)
    d = yaml.safe_load(config_file.read_text(encoding="utf-8-sig"))
    base = Path(d.get("path", config_file.parent))
    if not base.is_absolute():
        base = (ROOT / base).resolve()
    d["path"] = str(base)
    names = d.get("names", {})
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if names != NAMES:
        raise ValueError(f"Expected class mapping {NAMES}, got {names}")
    d["names"] = names
    return d


def dataset_root(filename):
    return Path(load_data(filename)["path"])


def split_images(data_file, split):
    d = load_data(data_file)
    folder = Path(d["path"]) / d[split]
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing {split} images: {folder}; run prepare first")
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images in {folder}")
    return images


def label_path(image):
    p = Path(image)
    parts = list(p.parts)
    # The pipeline uses a single images directory immediately above the split.
    positions = [i for i, part in enumerate(parts) if part == "images"]
    if not positions:
        raise ValueError(f"Not a YOLO images path: {p}")
    parts[positions[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(filename, width=1, height=1):
    import math
    rows = []
    for line_number, line in enumerate(Path(filename).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Invalid label {filename}:{line_number}")
        cls, x, y, w, h = values
        if cls not in NAMES or not (0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid class/size {filename}:{line_number}")
        if min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
            raise ValueError(f"Out-of-bounds label {filename}:{line_number}")
        rows.append([int(cls), (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
    return rows


def write_labels(filename, rows, width, height):
    lines = []
    for cls, x1, y1, x2, y2 in rows:
        lines.append(f"{cls} {(x1+x2)/2/width:.9f} {(y1+y2)/2/height:.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}")
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    Path(filename).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
