
"""Legacy COCO demo; importing this file has no model/download side effects."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from citrus.common import ROOT
    from citrus.experiment import pretrained
    from ultralytics import YOLO
    filename = pretrained("n")
    if not filename.is_file():
        raise FileNotFoundError(filename)
    results = YOLO(str(filename)).predict(source=str(ROOT / "datasets/images/test.jpg"), device="cpu",
        conf=.25, save=True, project=str(ROOT / "runs/detect"), name="coco_demo", exist_ok=False)
    for result in results:
        print(result.path, len(result.boxes))


if __name__ == "__main__":
    main()
