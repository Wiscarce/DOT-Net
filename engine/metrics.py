"""Binary metrics with tied-score grouping, positive class=AI, fixed threshold."""

import numpy as np


def binary_metrics(labels: list, scores: list, threshold: float = .5) -> dict:
    y, score = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or y.shape != score.shape or set(y.tolist()) != {0, 1} or not np.isfinite(score).all():
        raise ValueError("Metrics need finite scores and both binary classes")
    positive, negative = int(y.sum()), int((y == 0).sum())
    order = np.argsort(-score, kind="stable")
    ordered = y[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    tp = np.cumsum(ordered)[ends]
    fp = ends + 1 - tp
    recall, precision = tp / positive, tp / (ends + 1)
    ap = float(np.sum(np.diff(np.r_[0., recall]) * precision))
    tpr, fpr = np.r_[0., recall], np.r_[0., fp / negative]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    prediction = score >= threshold
    real_acc = float(np.mean(prediction[y == 0] == 0))
    fake_acc = float(np.mean(prediction[y == 1] == 1))
    return {"acc": float(np.mean(prediction == y)), "ap": ap, "auc": auc,
            "real_acc": real_acc, "fake_acc": fake_acc,
            "balanced_accuracy": (real_acc + fake_acc) / 2, "samples": len(y), "threshold": threshold}
