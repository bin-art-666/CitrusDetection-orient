"""AFSS scheduling core, separate from the model/training adapter.

Paper equations 1--16; documented finite-dataset rounding and coverage adaptations.
Epochs are zero-based here. Selected entries are committed only after an epoch.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass


@dataclass
class AFSSConfig:
    warmup_epochs: int = 5
    update_interval: int = 5
    easy_threshold: float = .85
    hard_threshold: float = .55
    easy_fraction: float = .02
    moderate_fraction: float = .4
    easy_review_gap: int = 10
    moderate_review_gap: int = 3
    score_confidence: float = .25
    score_iou: float = .5
    seed: int = 42

    def __post_init__(self):
        if not 0 <= self.hard_threshold <= self.easy_threshold <= 1:
            raise ValueError("Invalid AFSS difficulty thresholds")
        if not 0 < self.easy_fraction <= 1 or not 0 < self.moderate_fraction <= 1:
            raise ValueError("Invalid AFSS fractions")
        if min(self.warmup_epochs, self.update_interval, self.easy_review_gap, self.moderate_review_gap) < 1:
            raise ValueError("AFSS periods must be positive")
        if not 0 <= self.score_confidence <= 1 or not 0 < self.score_iou <= 1:
            raise ValueError("Invalid AFSS score confidence/IoU")


class AFSSSchedule:
    def __init__(self, keys, config=None):
        self.keys = list(keys)
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("AFSS requires nonempty unique image keys")
        self.config = config or AFSSConfig()
        self.scores = [0.] * len(self.keys)
        self.last_used = [-1] * len(self.keys)
        self.last_completed = -1

    def groups(self):
        cfg = self.config
        return dict(easy=[i for i, s in enumerate(self.scores) if s > cfg.easy_threshold],
                    moderate=[i for i, s in enumerate(self.scores) if cfg.hard_threshold <= s <= cfg.easy_threshold],
                    hard=[i for i, s in enumerate(self.scores) if s < cfg.hard_threshold])

    def select(self, epoch):
        if epoch != self.last_completed+1:
            raise ValueError(f"Expected epoch {self.last_completed+1}, got {epoch}")
        rng, cfg = random.Random(self.config.seed+epoch), self.config
        if epoch < cfg.warmup_epochs:
            selected = list(range(len(self.keys)))
        else:
            groups = self.groups()
            easy, moderate = groups["easy"], groups["moderate"]
            selected = list(groups["hard"])
            # Ceil and a minimum of one prevent an empty easy pool on tiny datasets.
            budget = math.ceil(len(easy)*cfg.easy_fraction)
            overdue = [i for i in easy if epoch-1-self.last_used[i] >= cfg.easy_review_gap]
            overdue.sort(key=lambda i: (self.last_used[i], i))
            # A singleton budget gets one forced review (small-dataset adaptation).
            forced = overdue[:max(1, budget//2)] if budget else []
            selected += forced + rng.sample([i for i in easy if i not in forced], budget-len(forced))
            forced = [i for i in moderate if epoch-1-self.last_used[i] >= cfg.moderate_review_gap]
            # All forced samples win over the nominal 40% budget (equation 9 may be negative).
            budget = max(math.ceil(len(moderate)*cfg.moderate_fraction), len(forced))
            selected += forced + rng.sample([i for i in moderate if i not in forced], budget-len(forced))
        rng.shuffle(selected)
        return selected

    def complete(self, epoch, selected):
        if epoch != self.last_completed+1 or len(selected) != len(set(selected)):
            raise ValueError("Invalid epoch completion")
        if not selected or any(i < 0 or i >= len(self.keys) for i in selected):
            raise ValueError("Invalid AFSS selected index")
        for i in selected:
            self.last_used[i] = epoch
        self.last_completed = epoch

    def needs_update(self, epoch):
        # Update after the last full-data warmup epoch, then every configured interval.
        return epoch+1 >= self.config.warmup_epochs and (epoch+1-self.config.warmup_epochs) % self.config.update_interval == 0

    def update(self, precision_recall_values):
        if len(precision_recall_values) != len(self.keys):
            raise ValueError("Scoring must cover every training image")
        values = [min(float(p), float(r)) for p, r in precision_recall_values]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("Scores must lie in [0,1]")
        self.scores = values

    def state_dict(self):
        return dict(keys=self.keys, config=asdict(self.config), scores=self.scores,
                    last_used=self.last_used, last_completed=self.last_completed)

    def load_state_dict(self, state):
        if state["keys"] != self.keys or state["config"] != asdict(self.config):
            raise ValueError("AFSS state dataset/config mismatch")
        if len(state["scores"]) != len(self.keys) or len(state["last_used"]) != len(self.keys):
            raise ValueError("Invalid AFSS state length")
        self.scores = state["scores"]
        self.last_used = state["last_used"]
        self.last_completed = state["last_completed"]
