
"""Inspect a local model; importing this file never downloads or runs a model."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from citrus.common import path
    from citrus.experiment import pretrained
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(pretrained("n")))
    filename = path(p.parse_args().model)
    if not filename.is_file():
        p.error(f"Missing local model: {filename}")
    from ultralytics import YOLO
    model = YOLO(str(filename))
    model.info()
    print(model.names)


if __name__ == "__main__":
    main()
