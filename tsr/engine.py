"""Evaluation loop and result serialization shared by train.py/evaluate.py."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import classification_metrics, confusion_matrix
from .utils import ensure_dir, save_json


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool = False,
    collect_logits: bool = False,
) -> Dict[str, Any]:
    """Run evaluation and return loss, metrics, confusion matrix and optional logits."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    targets: List[int] = []
    predictions: List[int] = []
    logits_parts: List[np.ndarray] = []
    use_amp = bool(use_amp and device.type == "cuda")

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())
        if collect_logits:
            logits_parts.append(logits.detach().float().cpu().numpy())

    cm = confusion_matrix(targets, predictions, num_classes)
    metrics = classification_metrics(cm)
    result: Dict[str, Any] = {
        "loss": total_loss / total_samples if total_samples else 0.0,
        **metrics,
        "confusion_matrix": cm,
    }
    if collect_logits:
        result["logits"] = np.concatenate(logits_parts, axis=0) if logits_parts else np.zeros((0, num_classes))
        result["targets"] = np.asarray(targets, dtype=np.int64)
    return result


def _metrics_without_matrix(result: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key not in ("confusion_matrix", "logits", "targets")}


def save_evaluation(
    output_dir: Any,
    prefix: str,
    result: Dict[str, Any],
    num_classes: int,
    class_names: Optional[List[str]] = None,
    save_confusion_png: bool = False,
) -> Dict[str, str]:
    """Write <prefix>_metrics.json, <prefix>_report.csv and confusion matrix CSV/PNG."""
    output_dir = ensure_dir(output_dir)
    if class_names is None:
        class_names = ["class_%02d" % i for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names length must equal num_classes")

    cm = np.asarray(result["confusion_matrix"], dtype=np.int64)
    metrics_path = output_dir / ("%s_metrics.json" % prefix)
    report_path = output_dir / ("%s_report.csv" % prefix)
    matrix_path = output_dir / ("%s_confusion_matrix.csv" % prefix)

    save_json(metrics_path, _metrics_without_matrix(result))

    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "precision", "recall", "f1", "support"])
        for item in result["per_class"]:
            writer.writerow(
                [
                    item["class_id"],
                    item["class_name"],
                    "%.6f" % item["precision"],
                    "%.6f" % item["recall"],
                    "%.6f" % item["f1"],
                    item["support"],
                ]
            )

    with matrix_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + ["pred_%02d" % i for i in range(num_classes)])
        for true_id in range(num_classes):
            writer.writerow([ "true_%02d" % true_id ] + cm[true_id].tolist())

    paths = {
        "metrics": str(metrics_path),
        "report": str(report_path),
        "confusion_matrix": str(matrix_path),
    }

    if save_confusion_png:
        png_path = output_dir / ("%s_confusion_matrix.png" % prefix)
        _save_confusion_plot(cm, class_names, png_path)
        paths["confusion_matrix_png"] = str(png_path)
    return paths


def _save_confusion_plot(cm: np.ndarray, class_names: List[str], path: Any) -> None:
    """Save a compact matplotlib heatmap without requiring seaborn."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_classes = cm.shape[0]
    fig_size = max(8.0, num_classes * 0.34)
    fig, ax = plt.subplots(figsize=(fig_size + 1.0, fig_size))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(num_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def now() -> float:
    return time.perf_counter()
