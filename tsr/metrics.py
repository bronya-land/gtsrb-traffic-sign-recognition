"""Classification metrics implemented with NumPy only."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


def confusion_matrix(
    targets: Iterable[int], predictions: Iterable[int], num_classes: int
) -> np.ndarray:
    """Return a (num_classes, num_classes) matrix; rows=true, cols=predicted."""
    targets = np.asarray(list(targets), dtype=np.int64)
    predictions = np.asarray(list(predictions), dtype=np.int64)
    if targets.shape != predictions.shape:
        raise ValueError("targets and predictions must have the same length")
    cm = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    if targets.size:
        if targets.min() < 0 or targets.max() >= num_classes:
            raise ValueError("target label out of range")
        if predictions.min() < 0 or predictions.max() >= num_classes:
            raise ValueError("predicted label out of range")
        np.add.at(cm, (targets, predictions), 1)
    return cm


def classification_metrics(
    cm: np.ndarray, class_names: Optional[List[str]] = None
) -> Dict[str, object]:
    """Compute accuracy plus per-class/macro/weighted precision, recall and F1.

    Macro averages are over classes with non-zero support.
    """
    cm = np.asarray(cm, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion matrix must be square")
    num_classes = cm.shape[0]
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm).astype(np.float64)
    total = float(cm.sum())
    accuracy = float(tp.sum() / total) if total > 0 else 0.0

    precision = np.divide(
        tp,
        predicted.astype(np.float64),
        out=np.zeros(num_classes, dtype=np.float64),
        where=predicted > 0,
    )
    recall = np.divide(
        tp,
        support.astype(np.float64),
        out=np.zeros(num_classes, dtype=np.float64),
        where=support > 0,
    )
    denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denom,
        out=np.zeros(num_classes, dtype=np.float64),
        where=denom > 0,
    )

    present = support > 0
    if class_names is None:
        class_names = ["class_%02d" % i for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names length must equal num_classes")

    per_class = []
    for i in range(num_classes):
        per_class.append(
            {
                "class_id": i,
                "class_name": str(class_names[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )

    def macro(values: np.ndarray) -> float:
        return float(values[present].mean()) if present.any() else 0.0

    def weighted(values: np.ndarray) -> float:
        return (
            float((values * support).sum() / total) if total > 0 else 0.0
        )

    return {
        "accuracy": accuracy,
        "macro_precision": macro(precision),
        "macro_recall": macro(recall),
        "macro_f1": macro(f1),
        "weighted_precision": weighted(precision),
        "weighted_recall": weighted(recall),
        "weighted_f1": weighted(f1),
        "num_samples": int(total),
        "per_class": per_class,
    }


def top_k_accuracy(
    logits: np.ndarray, targets: Iterable[int], k: int = 5
) -> float:
    """Optional helper for top-k accuracy; inputs are NumPy arrays."""
    logits = np.asarray(logits)
    targets = np.asarray(list(targets), dtype=np.int64)
    if logits.ndim != 2 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must be (N, C) and match targets")
    k = min(int(k), logits.shape[1])
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    hits = (topk == targets[:, None]).any(axis=1)
    return float(hits.mean()) if hits.size else 0.0
