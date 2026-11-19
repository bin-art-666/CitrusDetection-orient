"""Single-device AFSS adapter for the pinned Ultralytics 8.4.213 trainer.

The stock loop retains its full-data `nb` for epoch-based scheduling/progress.
Actual loader length shrinks. We require one optimizer step per batch (nbs=batch)
so shortened epochs never leave unapplied accumulated gradients. LR warmup finishes
before adaptive sampling. Sampler state, optimizer and EMA remain continuous.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import ultralytics
from torch.utils.data import DataLoader, Sampler
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy

from .afss import AFSSConfig, AFSSSchedule
from .common import dataset_root, digest, read_json, write_json
from .metrics import precision_recall


class SelectedSampler(Sampler):
    def __init__(self, size):
        self.indices = list(range(size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class EpochLoader(DataLoader):
    """Finite loader: no prefetched samples can leak from a previous epoch."""
    def reset(self):
        pass  # workers=0; every __iter__ is fresh

    def close(self):
        pass


class AFSSDetectionTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        if ultralytics.__version__ != "8.4.213":
            raise RuntimeError("AFSS adapter requires ultralytics==8.4.213; use the pinned requirements")
        super().__init__(*args, **kwargs)
        if self.world_size > 1 or self.args.workers != 0 or self.args.batch < 1:
            raise ValueError("AFSS supports one device, workers=0 and explicit positive batch only")
        if self.args.nbs != self.args.batch or self.args.compile or self.args.time:
            raise ValueError("AFSS requires nbs=batch, compile=False, no time-based epoch rescheduling")
        if self.args.fraction != 1 or self.args.rect or self.args.close_mosaic:
            raise ValueError("AFSS requires fraction=1, rect=False and close_mosaic=0")
        if any(getattr(self.args, k, 0) for k in ("mosaic", "mixup", "cutmix", "copy_paste")):
            raise ValueError("Cross-image augmentation must be disabled to respect AFSS sampling")
        root = dataset_root(self.args.data)
        settings = root / "afss_config.json"
        self.afss_config = AFSSConfig(**read_json(settings)) if settings.exists() else AFSSConfig(seed=self.args.seed)
        if self.args.warmup_epochs > self.afss_config.warmup_epochs:
            raise ValueError("LR warmup must finish before AFSS sampling starts")
        self.afss_fingerprint = digest(root / "manifest.json")
        self.afss_dir = Path(self.save_dir) / "afss"
        self.add_callback("on_train_start", self._afss_start)
        self.add_callback("on_train_epoch_start", self._afss_epoch_start)
        self.add_callback("on_train_epoch_end", self._afss_epoch_end)
        self.add_callback("on_model_save", self._afss_save)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode="train", batch=batch_size)
        keys = [str(Path(p).resolve()) for p in dataset.im_files]
        if hasattr(self, "afss_schedule"):
            if self.afss_schedule.keys != keys:
                raise ValueError("Training data changed during AFSS")
        else:
            self.afss_schedule = AFSSSchedule(keys, self.afss_config)
        self.afss_sampler = SelectedSampler(len(dataset))
        return EpochLoader(dataset, batch_size=batch_size, sampler=self.afss_sampler,
                           num_workers=0, collate_fn=dataset.collate_fn, drop_last=False)

    def _afss_start(self, trainer):
        if self.start_epoch:
            filename = self.afss_dir / f"state_epoch_{self.start_epoch:04}.json"
            state = read_json(filename)
            if state["manifest_sha256"] != self.afss_fingerprint:
                raise ValueError("Cannot resume AFSS: dataset manifest changed")
            self.afss_schedule.load_state_dict(state["schedule"])
            if self.afss_schedule.last_completed != self.start_epoch-1:
                raise ValueError("AFSS state/checkpoint epoch mismatch")
        scoring = self.build_dataset(self.data["train"], mode="val", batch=self.batch_size)
        scoring_files = {str(Path(p).resolve()) for p in scoring.im_files}
        if scoring_files != set(self.afss_schedule.keys):
            raise ValueError("AFSS scoring must use exactly the training set")
        self.afss_score_loader = EpochLoader(scoring, batch_size=self.batch_size, num_workers=0,
                                             collate_fn=scoring.collate_fn)
        write_json(self.afss_dir / "protocol.json", dict(manifest_sha256=self.afss_fingerprint,
            config=self.afss_schedule.state_dict()["config"],
            adaptations=["ceil sampling budgets; minimum one easy sample when nonempty",
                         "easy forced quota=max(1,floor(budget/2)); singleton exceeds paper's 50% cap",
                         "moderate forced coverage overrides 40% budget; gap follows equation 7",
                         "background-only images: P=R=1 iff no predictions, otherwise 0",
                         "nominal full-data nb for stock epoch LR schedule/progress; actual batches logged",
                         "single device/workers=0; nbs=batch; no cross-image augmentation"]))

    def _afss_epoch_start(self, trainer):
        self.afss_selected = self.afss_schedule.select(self.epoch)
        self.afss_sampler.indices = self.afss_selected
        self.accumulate = 1
        self._oom_retries = 3  # fail explicitly instead of silently rebuilding at another batch size
        self.afss_epoch_started = time.perf_counter()

    @torch.inference_mode()
    def _score_training_images(self):
        model = self.ema.ema
        was_training = model.training
        model.eval()
        scores = {}
        try:
            for batch in self.afss_score_loader:
                image = batch["img"].to(self.device).float()/255
                outputs = non_max_suppression(model(image), conf_thres=self.afss_config.score_confidence,
                    iou_thres=.7, nc=2, max_det=self.args.max_det, max_time_img=10.)
                height, width = image.shape[2:]
                for i, detections in enumerate(outputs):
                    mask = batch["batch_idx"] == i
                    boxes = xywh2xyxy(batch["bboxes"][mask]).cpu()
                    boxes *= torch.tensor([width, height, width, height])
                    cls = batch["cls"][mask].reshape(-1, 1).cpu()
                    targets = torch.cat([cls, boxes], dim=1).tolist()
                    predictions = detections[:, [5, 4, 0, 1, 2, 3]].cpu().tolist()
                    key = str(Path(batch["im_file"][i]).resolve())
                    scores[key] = precision_recall(predictions, targets, self.afss_config.score_iou)
        finally:
            model.train(was_training)
        self.afss_schedule.update([scores[key] for key in self.afss_schedule.keys])

    def _afss_epoch_end(self, trainer):
        self.afss_schedule.complete(self.epoch, self.afss_selected)
        started = time.perf_counter()
        if self.afss_schedule.needs_update(self.epoch):
            self._score_training_images()
        scoring_seconds = time.perf_counter()-started
        log = dict(epoch=self.epoch+1, selected_images=len(self.afss_selected),
                   actual_batches=math.ceil(len(self.afss_selected)/self.batch_size),
                   nominal_images=len(self.afss_schedule.keys), indices=self.afss_selected,
                   groups={k: len(v) for k, v in self.afss_schedule.groups().items()},
                   scoring_seconds=scoring_seconds, train_and_score_seconds=time.perf_counter()-self.afss_epoch_started)
        write_json(self.afss_dir / f"epoch_{self.epoch+1:04}.json", log)

    def _afss_save(self, trainer):
        write_json(self.afss_dir / f"state_epoch_{self.epoch+1:04}.json",
                   dict(manifest_sha256=self.afss_fingerprint, schedule=self.afss_schedule.state_dict()))
