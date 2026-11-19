"""Confidence-ordered one-to-one detection matching and explicit metric conventions.

AP uses 101 recall points and IoU .50:.05:.95, without COCO area ranges.
P/R/F1 use one locked confidence and IoU=.5. No test-set threshold optimization.
"""
from __future__ import annotations

import numpy as np

from .common import NAMES, write_csv, write_json

IOU_THRESHOLDS = np.linspace(.5, .95, 10)


def box_iou(a, b):
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    inter = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    aa = np.maximum(0, a[:, 2:]-a[:, :2]).prod(1)
    bb = np.maximum(0, b[:, 2:]-b[:, :2]).prod(1)
    return inter/np.maximum(aa[:, None]+bb[None, :]-inter, 1e-12)


def match(predictions, targets, threshold=.5, class_aware=True):
    """Pred: [class, confidence, x1,y1,x2,y2]; GT: [class,x1,y1,x2,y2]."""
    p = np.asarray(predictions, dtype=float).reshape(-1, 6)
    t = np.asarray(targets, dtype=float).reshape(-1, 5)
    pairs, used = [], set()
    overlaps = box_iou(p[:, 2:], t[:, 1:])
    for i in np.argsort(-p[:, 1], kind="stable"):
        candidates = [j for j in range(len(t)) if j not in used and (not class_aware or p[i, 0] == t[j, 0])]
        if not candidates:
            continue
        j = max(candidates, key=lambda j: overlaps[i, j])
        if overlaps[i, j] >= threshold:
            pairs.append((int(i), j))
            used.add(j)
    return pairs


def precision_recall(predictions, targets, threshold=.5):
    tp = len(match(predictions, targets, threshold))
    # Empty ground-truth images are learned iff no false detections remain.
    p = tp/len(predictions) if len(predictions) else float(not len(targets))
    r = tp/len(targets) if len(targets) else float(not len(predictions))
    return p, r


def nms(predictions, threshold=.5, max_det=1000):
    p = np.asarray(predictions, dtype=float).reshape(-1, 6)
    keep = []
    order = list(np.argsort(-p[:, 1], kind="stable"))
    while order and len(keep) < max_det:
        i, *rest = order
        keep.append(i)
        if not rest:
            break
        overlaps = box_iou(p[i:i+1, 2:], p[rest, 2:])[0]
        order = [j for j, overlap in zip(rest, overlaps) if p[i, 0] != p[j, 0] or overlap <= threshold]
    return p[keep].tolist()


def summarize(records, confidence=.25):
    per_class = {c: dict(scores=[], correct=[], targets=0, tp=0, fp=0, fn=0) for c in NAMES}
    confusion = np.zeros((3, 3), dtype=int)  # rows true, columns predicted; 2 = background
    for record in records:
        p = np.asarray(record["predictions"], dtype=float).reshape(-1, 6)
        t = np.asarray(record["targets"], dtype=float).reshape(-1, 5)
        correct = np.zeros((len(p), len(IOU_THRESHOLDS)), dtype=bool)
        for k, threshold in enumerate(IOU_THRESHOLDS):
            for i, _ in match(p, t, float(threshold)):
                correct[i, k] = True
        selected = p[p[:, 1] >= confidence]
        matched = match(selected, t)
        for c in NAMES:
            stat = per_class[c]
            mask = p[:, 0] == c
            stat["scores"].extend(p[mask, 1].tolist())
            stat["correct"].extend(correct[mask].tolist())
            target_count = int((t[:, 0] == c).sum())
            tp = sum(selected[i, 0] == c for i, _ in matched)
            stat["targets"] += target_count
            stat["tp"] += int(tp)
            stat["fp"] += int((selected[:, 0] == c).sum())-int(tp)
            stat["fn"] += target_count-int(tp)
        pairs = match(selected, t, class_aware=False)
        matched_p, matched_t = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, j in pairs:
            confusion[int(t[j, 0]), int(selected[i, 0])] += 1
        for i in set(range(len(selected)))-matched_p:
            confusion[2, int(selected[i, 0])] += 1
        for j in set(range(len(t)))-matched_t:
            confusion[int(t[j, 0]), 2] += 1
    rows, curves = [], {}
    for c, stat in per_class.items():
        scores = np.asarray(stat["scores"])
        correct = np.asarray(stat["correct"], dtype=bool).reshape(-1, 10)
        order = np.argsort(-scores, kind="stable")
        correct = correct[order]
        tp_curve, fp_curve = correct.cumsum(0), (~correct).cumsum(0)
        recall = tp_curve/max(stat["targets"], 1)
        precision = tp_curve/np.maximum(tp_curve+fp_curve, 1)
        aps = []
        for k in range(10):
            ap = sum(float(precision[recall[:, k] >= r, k].max(initial=0)) for r in np.linspace(0, 1, 101))/101
            aps.append(ap)
        tp, fp, fn = stat["tp"], stat["fp"], stat["fn"]
        p, r = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
        present = stat["targets"] > 0
        rows.append(dict(class_id=c, category=NAMES[c], targets=stat["targets"], tp=tp, fp=fp, fn=fn,
                         precision=p, recall=r if present else None, f1=2*tp/max(2*tp+fp+fn, 1) if present else None,
                         map50=aps[0] if present else None, map50_95=float(np.mean(aps)) if present else None))
        curves[c] = dict(recall=recall[:, 0].tolist(), precision=precision[:, 0].tolist())
    present_rows = [r for r in rows if r["targets"]]
    overall = dict(class_id="all", category="All (macro over GT-present classes)",
                   **{k: sum(r[k] for r in rows) for k in ("targets", "tp", "fp", "fn")})
    for k in ("precision", "recall", "f1", "map50", "map50_95"):
        overall[k] = float(np.mean([r[k] for r in present_rows])) if present_rows else None
    rows.append(overall)
    return dict(confidence=confidence, operating_iou=.5, ap_protocol="101-point interpolated AP, IoU=.50:.05:.95; no area ranges",
                rows=rows, confusion=confusion.tolist(), pr_curves=curves)


def confidence_curves(records, select_best=True):
    """Reuse matched prediction correctness; thresholding preserves confidence order."""
    stats = {c: dict(scores=[], tp=[], targets=0) for c in NAMES}
    for record in records:
        p = np.asarray(record["predictions"], dtype=float).reshape(-1, 6)
        t = np.asarray(record["targets"], dtype=float).reshape(-1, 5)
        correct = {i for i, _ in match(p, t)}
        for c in NAMES:
            stats[c]["targets"] += int((t[:, 0] == c).sum())
            for i in np.flatnonzero(p[:, 0] == c):
                stats[c]["scores"].append(p[i, 1])
                stats[c]["tp"].append(i in correct)
    thresholds = np.linspace(.01, .99, 99)
    values = {c: [] for c in NAMES}
    for c, stat in stats.items():
        scores = np.asarray(stat["scores"])
        tp = np.asarray(stat["tp"], dtype=bool)
        for threshold in thresholds:
            selected = scores >= threshold
            true = int(tp[selected].sum())
            values[c].append(2*true/max(int(selected.sum())+stat["targets"], 1))
    present = [c for c, stat in stats.items() if stat["targets"]]
    if not present:
        raise ValueError("No ground-truth instances to calibrate")
    macro = np.mean([values[c] for c in present], axis=0)
    # Prefer the higher threshold on ties, deterministically.
    result = dict(thresholds=thresholds.tolist(), f1=values, macro_f1=macro.tolist())
    if select_best:
        best = max(range(len(thresholds)), key=lambda i: (round(float(macro[i]), 12), i))
        result["best"] = float(thresholds[best])
    return result


def save_report(output, records, confidence, metadata):
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = summarize(records, confidence)
    report["metadata"] = metadata
    curves = confidence_curves(records, select_best=metadata.get("split") != "test")
    write_json(output / "metrics.json", report)
    write_csv(output / "metrics.csv", report["rows"])
    write_json(output / "predictions.json", records)
    write_json(output / "confidence_curves.json", curves)
    for kind in ("PR", "F1"):
        fig, ax = plt.subplots(figsize=(6, 5))
        for c, name in NAMES.items():
            if kind == "PR":
                curve = report["pr_curves"][c]
                ax.plot(curve["recall"], curve["precision"], label=name)
            else:
                ax.plot(curves["thresholds"], curves["f1"][c], label=name)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall" if kind == "PR" else "Confidence",
               ylabel="Precision" if kind == "PR" else "F1")
        if kind == "F1":
            ax.axvline(confidence, color="black", linestyle="--", label="Locked threshold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"{kind}_curve.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    matrix = np.asarray(report["confusion"])
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=["Tree", "Ground", "Background"],
           yticklabels=["Tree", "Ground", "Background"], xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return report
