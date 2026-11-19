"""Full-image and overlapping grid inference; all returned boxes use original pixels."""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image, ImageDraw

from .common import IMAGE_SUFFIXES, NAMES, path
from .data import grid_windows
from .metrics import nms


class Detector:
    def __init__(self, weights, imgsz=640, device="cpu", confidence=.001, nms_iou=.5, max_det=1000):
        from ultralytics import YOLO
        weights = path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Missing trained weights: {weights}")
        self.model = YOLO(str(weights))
        if self.model.names != NAMES:
            raise ValueError("Use a trained two-class CitDet checkpoint, not COCO pretrained weights")
        self.options = dict(imgsz=imgsz, device=device, conf=confidence, iou=nms_iou,
                            max_det=max_det, verbose=False, save=False)
        self.nms_iou, self.max_det = nms_iou, max_det

    def predict(self, image, mode="full", grid=3, overlap=.2):
        image = image.convert("RGB")
        windows = [(0, 0, image.width, image.height)] if mode == "full" else grid_windows(*image.size, grid, overlap)
        predictions = []
        for left, top, right, bottom in windows:
            result = self.model.predict(source=image.crop((left, top, right, bottom)), **self.options)[0]
            for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist():
                predictions.append([int(cls), conf, max(0., x1+left), max(0., y1+top),
                                    min(float(image.width), x2+left), min(float(image.height), y2+top)])
        return nms(predictions, self.nms_iou, self.max_det)


def draw_prediction(image, predictions, confidence):
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    counts = {name: 0 for name in NAMES.values()}
    for cls, conf, x1, y1, x2, y2 in predictions:
        if conf < confidence:
            continue
        name = NAMES[int(cls)]
        counts[name] += 1
        color = "magenta" if cls == 0 else "yellow"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1, max(0, y1-12)), f"{name} {conf:.2f}", fill=color, stroke_width=1, stroke_fill="black")
    draw.rectangle((0, 0, min(image.width, 440), 28), fill="black")
    draw.text((5, 5), f"Tree: {counts[NAMES[0]]}    Ground: {counts[NAMES[1]]}", fill="white")
    return image, counts


def run_predictions(weights, source, output, confidence=.25, mode="full", grid=3, overlap=.2, imgsz=640, device="cpu"):
    from .common import write_csv, write_json
    source, output = path(source), path(output)
    images = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images in {source}")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True)
    detector = Detector(weights, imgsz, device, confidence)
    counts, records = [], []
    for filename in images:
        with Image.open(filename) as image:
            start = time.perf_counter()
            predictions = detector.predict(image, mode, grid, overlap)
            elapsed = time.perf_counter()-start
            rendered, count = draw_prediction(image, predictions, confidence)
            relative = Path(filename.name) if source.is_file() else filename.relative_to(source)
            target = (output / relative).with_suffix(".jpg")
            target.parent.mkdir(parents=True, exist_ok=True)
            rendered.save(target, quality=95)
            counts.append(dict(image=relative.as_posix(), **count, inference_seconds=elapsed))
            records.append(dict(image=str(filename), predictions=predictions))
    write_csv(output / "counts.csv", counts)
    write_json(output / "predictions.json", records)
