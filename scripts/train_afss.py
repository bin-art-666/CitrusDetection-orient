"""Compatibility CLI; no work is performed on import."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from citrus.cli import entry

if __name__ == "__main__":
    raise SystemExit(entry(["train", "--experiment", "best_afss", *sys.argv[1:]]))
