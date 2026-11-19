"""Exercise the real pinned trainer setup, loaders and scoring WITHOUT training.

No train(), backward() or optimizer step is called. Only a randomly initialized
two-class network is evaluated on synthetic fixture images. No metrics are
presented as experiment results; temporary files are removed on exit.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import torch
    from citrus.common import ROOT, write_json
    from citrus.data import prepare
    from citrus.experiment import yaml_file
    from citrus.trainer import AFSSDetectionTrainer
    from tests.test_pipeline import fixture
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="no_train_smoke_", dir=ROOT / "tmp") as temp:
        temp = Path(temp)
        fixture(temp / "raw")
        prepare(temp / "raw", temp / "dataset")
        settings = yaml_file("config/train.yaml")
        settings.update(model="yolo26n.yaml", data=str(temp / "dataset/dataset.yaml"),
                        project=str(temp / "runs"), name="no_training", exist_ok=True,
                        epochs=6, imgsz=64, batch=2, nbs=2, plots=False, save=False)
        trainer = AFSSDetectionTrainer(overrides=settings)
        trainer._setup_train()  # setup only: optimizer construction, NO optimizer steps
        trainer._afss_start(trainer)
        trainer.epoch = 0
        trainer._afss_epoch_start(trainer)
        batches = list(trainer.train_loader)
        assert sum(len(b["im_file"]) for b in batches) == len(trainer.afss_schedule.keys)
        before = [p.detach().clone() for p in trainer.ema.ema.parameters()]
        trainer._score_training_images()  # inference_mode only
        assert all(torch.equal(a, b) for a, b in zip(before, trainer.ema.ema.parameters()))
        assert all(p.grad is None for p in trainer.model.parameters())
        # Temporary RANDOM checkpoint exercises the public prediction path too.
        import copy
        from PIL import Image
        from ultralytics import YOLO
        from citrus.inference import Detector
        shell = YOLO("yolo26n.yaml", verbose=False)
        shell.model = copy.deepcopy(trainer.ema.ema)
        shell.save(temp / "random_not_trained.pt")
        detector = Detector(temp / "random_not_trained.pt", imgsz=64)
        image = Image.new("RGB", (90, 120), "green")
        assert isinstance(detector.predict(image), list)
        assert isinstance(detector.predict(image, mode="sliding"), list)
        trainer.afss_schedule.complete(0, trainer.afss_selected)
        # Exercise a reduced epoch loader without running any network optimization.
        trainer.afss_schedule.scores = [.9]*len(trainer.afss_schedule.keys)
        trainer.afss_schedule.last_completed = 4
        trainer.afss_schedule.last_used = [0]*len(trainer.afss_schedule.keys)
        trainer.epoch = 5
        trainer._afss_epoch_start(trainer)
        selected = [f for batch in trainer.train_loader for f in batch["im_file"]]
        assert len(selected) == len(trainer.afss_selected) < len(trainer.afss_schedule.keys)
        write_json(ROOT / "runs/no_training_smoke.json", dict(status="passed", training_started=False,
            setup=True, data_batches=True, ema_forward_scoring=True, weights_unchanged=True,
            reduced_epoch_loader=True, public_full_and_sliding_prediction=True, gradients_present=False))
        trainer.train_loader.close()
        trainer.test_loader.close()
    print("PASS: real trainer setup/data/scoring checked; no training or weight updates")


if __name__ == "__main__":
    main()
