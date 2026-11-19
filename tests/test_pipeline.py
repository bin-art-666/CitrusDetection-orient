"""No training: end-to-end data checks, numerical metrics and sampler state."""
import copy
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from citrus.afss import AFSSConfig, AFSSSchedule
from citrus.common import label_path, read_json, read_labels
from citrus.data import clip_boxes, grid_windows, prepare, safe_extract, tile_dataset
from citrus.experiment import check_dataset, train
from citrus.metrics import box_iou, confidence_curves, match, nms, precision_recall, summarize


def fixture(root):
    for split, trees in (("train", [1, 2, 3, 4, 5]), ("test", [9])):
        folder = root / split
        (folder / "images").mkdir(parents=True)
        images, annotations = [], []
        for tree in trees:
            for side in ("Front", "Back"):
                i = len(images)
                name = f"Bingo_Plot{tree}_Plant1_Tree{side}_jpeg.jpg"
                Image.new("RGB", (90, 120), (tree*20, i*10, 20)).save(folder / "images" / name)
                images.append(dict(id=i, file_name=name, width=90, height=120))
                if i % 3:
                    annotations.extend([
                        dict(id=len(annotations), image_id=i, category_id=17, bbox=[20, 10, 30, 40]),
                        dict(id=len(annotations)+1, image_id=i, category_id=5, bbox=[60, 100, 10, 10])])
        (folder / f"{split}_annotations.json").write_text(json.dumps(dict(images=images, annotations=annotations,
            categories=[dict(id=99, name="parent"), dict(id=17, name="Fruit on Tree"), dict(id=5, name="Fruit on Ground")])))


class DataTests(unittest.TestCase):
    def test_conversion_tiling_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            prepare(root / "raw", root / "full", .2, 7)
            audit = check_dataset(root / "full/dataset.yaml")
            self.assertEqual(audit["splits"]["test"]["images"], 2)
            records = read_json(root / "full/manifest.json")["images"]
            self.assertFalse({r["tree_id"] for r in records if r["split"] == "train"} &
                             {r["tree_id"] for r in records if r["split"] == "val"})
            sample = next(r for r in records if r["boxes"])
            rows = read_labels(label_path(root / "full" / sample["image"]), 90, 120)
            self.assertEqual([r[0] for r in rows], [0, 1])
            self.assertAlmostEqual(rows[0][1], 20, places=5)
            tile_dataset(root / "full/dataset.yaml", root / "tiles")
            tiled = check_dataset(root / "tiles/dataset.yaml")
            self.assertEqual(sum(s["images"] for s in tiled["splits"].values()), 12*9)
            with self.assertRaises(FileExistsError):
                prepare(root / "raw", root / "full")

    def test_tile_border_fragments_and_odd_dimensions(self):
        windows = grid_windows(101, 137)
        self.assertEqual(sum((r-l)*(b-t) for l, t, r, b in windows), 101*137)
        self.assertEqual(clip_boxes([[0, 20, 20, 50, 50]], (30, 30, 60, 60)), [[0, 0, 0, 20, 20]])
        self.assertEqual(clip_boxes([[1, 0, 0, 10, 10]], (10, 0, 20, 20)), [])
        self.assertEqual(clip_boxes([[1, 0, 0, 10+1e-7, 10]], (10, 0, 20, 20)), [])
        self.assertEqual(len(grid_windows(101, 137, overlap=.2)), 9)

    def test_zip_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            z = Path(temp) / "bad.zip"
            with zipfile.ZipFile(z, "w") as archive:
                archive.writestr("../escape.txt", "unsafe")
            with self.assertRaises(ValueError):
                safe_extract(z, Path(temp) / "out")
            self.assertFalse((Path(temp) / "escape.txt").exists())

    def test_unknown_used_category_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            file = root / "raw/train/train_annotations.json"
            d = read_json(file)
            d["annotations"][0]["category_id"] = 99
            file.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                prepare(root / "raw", root / "out")


class MetricsTests(unittest.TestCase):
    def test_perfect_ap_and_f1(self):
        report = summarize([dict(targets=[[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]],
            predictions=[[0, .9, 0, 0, 10, 10], [1, .8, 20, 20, 30, 30]])])
        self.assertEqual(report["rows"][-1]["map50_95"], 1)
        self.assertEqual(report["rows"][-1]["f1"], 1)

    def test_duplicate_class_error_and_background(self):
        target = [[0, 0, 0, 10, 10]]
        preds = [[0, .9, 0, 0, 10, 10], [0, .8, 0, 0, 10, 10]]
        report = summarize([dict(targets=target, predictions=preds)])
        self.assertEqual(report["rows"][0]["precision"], .5)
        self.assertEqual(len(match(preds, target)), 1)
        wrong = summarize([dict(targets=target, predictions=[[1, .9, 0, 0, 10, 10]])])
        self.assertEqual(wrong["confusion"][0][1], 1)
        self.assertIsNone(wrong["rows"][1]["map50"])
        self.assertEqual(precision_recall([], []), (1, 1))
        self.assertEqual(precision_recall(preds, []), (0, 0))
        self.assertEqual(precision_recall([], target), (0, 0))

    def test_best_unmatched_gt(self):
        targets = [[0, 0, 0, 10, 10], [0, 2, 0, 12, 10]]
        preds = [[0, .9, 0, 0, 10, 10], [0, .8, 0, 0, 10, 10]]
        self.assertEqual(len(match(preds, targets)), 2)

    def test_class_aware_nms(self):
        preds = [[0, .9, 0, 0, 10, 10], [0, .8, 0, 0, 10, 10], [1, .7, 0, 0, 10, 10]]
        self.assertEqual(len(nms(preds)), 2)
        self.assertAlmostEqual(box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0], 1/3)

    def test_calibration(self):
        records = [dict(targets=[[0, 0, 0, 10, 10]], predictions=[
            [0, .9, 0, 0, 10, 10], [0, .4, 30, 30, 40, 40]])]
        chosen = confidence_curves(records)["best"]
        self.assertGreater(chosen, .4)
        self.assertLessEqual(chosen, .9)


class AFSSTests(unittest.TestCase):
    def test_sampling_thresholds_and_restore(self):
        cfg = AFSSConfig(warmup_epochs=1, seed=3)
        schedule = AFSSSchedule([str(i) for i in range(100)], cfg)
        first = schedule.select(0)
        self.assertEqual(len(first), 100)
        schedule.complete(0, first)
        schedule.update([(.9, .9)]*50+[(.7, .7)]*30+[(.2, .2)]*20)
        selected = schedule.select(1)
        self.assertTrue(set(range(80, 100)) <= set(selected))
        self.assertEqual(len(selected), 1+12+20)
        restored = AFSSSchedule(schedule.keys, cfg)
        restored.load_state_dict(copy.deepcopy(schedule.state_dict()))
        self.assertEqual(restored.select(1), selected)
        boundaries = AFSSSchedule(["a", "b", "c"], cfg)
        boundaries.update([(.55, .55), (.85, .85), (.9, .9)])
        self.assertEqual(boundaries.groups(), dict(easy=[2], moderate=[0, 1], hard=[]))

    def test_forced_review_overrides_budget(self):
        schedule = AFSSSchedule([str(i) for i in range(20)], AFSSConfig(warmup_epochs=1))
        schedule.last_completed = 20
        schedule.last_used = [0]*20
        schedule.scores = [.9]*10+[.7]*10
        selected = schedule.select(21)
        self.assertTrue(set(range(10, 20)) <= set(selected))
        self.assertEqual(len(selected), 11)

    def test_wrong_resume_and_update_period(self):
        s, t = AFSSSchedule(["a", "b"]), AFSSSchedule(["b", "a"])
        with self.assertRaises(ValueError):
            t.load_state_dict(s.state_dict())
        self.assertTrue(s.needs_update(4))
        self.assertTrue(s.needs_update(9))
        self.assertFalse(s.needs_update(5))


class SafetyTests(unittest.TestCase):
    def test_dry_run_never_imports_yolo(self):
        with patch.dict("sys.modules", {"ultralytics": None}):
            plan = train("best_tiled_afss", base_scale="n", dry_run=True)
        self.assertEqual(plan["experiment"]["strategy"], "afss")
        self.assertEqual(plan["options"]["nbs"], plan["options"]["batch"])

    def test_no_test_calibration_or_unlocked_threshold(self):
        from citrus.evaluate import evaluate
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            prepare(root / "raw", root / "full")
            with patch("citrus.evaluate.Detector", side_effect=AssertionError("must not infer")):
                with self.assertRaises(ValueError):
                    evaluate(root / "missing.pt", root / "full/dataset.yaml", root / "out", split="test")
                with self.assertRaises(ValueError):
                    evaluate(root / "missing.pt", root / "full/dataset.yaml", root / "out", split="test", calibrate=True)


class EvaluationIntegrationTests(unittest.TestCase):
    def test_validation_test_report_roundtrip_and_weight_guard(self):
        from citrus.evaluate import evaluate
        from citrus.experiment import collect_results

        class SyntheticDetector:
            def predict(self, image, *args):
                return [[0, .9, 20, 10, 50, 50], [1, .8, 60, 100, 70, 110]]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            prepare(root / "raw", root / "full")
            weights = root / "synthetic.pt"
            weights.write_bytes(b"synthetic test fixture, not a model")
            with patch("citrus.evaluate.Detector", return_value=SyntheticDetector()):
                evaluate(weights, root / "full/dataset.yaml", root / "val", calibrate=True, previews=1)
                threshold = root / "val/threshold.json"
                evaluate(weights, root / "full/dataset.yaml", root / "test/run", split="test", threshold_file=threshold, previews=1)
                self.assertTrue((root / "test/run/PR_curve.png").is_file())
                self.assertTrue((root / "test/run/confusion_matrix.png").is_file())
                self.assertNotIn("best", read_json(root / "test/run/confidence_curves.json"))
                collect_results(root / "test", root / "table.csv")
                self.assertTrue((root / "table.csv").is_file())
                weights.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    evaluate(weights, root / "full/dataset.yaml", root / "mismatch", split="test", threshold_file=threshold)


if __name__ == "__main__":
    unittest.main()
