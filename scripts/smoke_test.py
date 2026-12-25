#!/usr/bin/env python
"""Quick dependency/model sanity check that does not need the GTSRB data."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tsr.data import build_transforms
from tsr.metrics import classification_metrics, confusion_matrix
from tsr.models import MODEL_REGISTRY, build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=43)
    parser.add_argument("--json", default="", help="可选：把参数量写入 JSON 文件")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("Python: %s" % platform.python_version())
    print("torch: %s | torchvision: %s | numpy: %s | Pillow: %s"
          % (torch.__version__, torchvision.__version__, np.__version__, PIL.__version__))
    print("CUDA available: %s" % torch.cuda.is_available())

    torch.manual_seed(42)
    x = torch.randn(2, 3, args.image_size, args.image_size)
    params = {}
    for name in MODEL_REGISTRY:
        model = build_model(name, num_classes=args.num_classes)
        model.train()
        logits = model(x)
        if tuple(logits.shape) != (2, args.num_classes):
            raise AssertionError("%s returned shape %r" % (name, tuple(logits.shape)))
        loss = logits.mean()
        loss.backward()
        params[name] = count_parameters(model)
        print("%-14s params=%s output=%r" % (name, format(params[name], ","), tuple(logits.shape)))

    # A tiny transform check, including the vectorized RandomErasing branch.
    image = Image.fromarray(np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8))
    train_transform = build_transforms(args.image_size, train=True)
    tensor = train_transform(image)
    print("Transform check: %r" % (tuple(tensor.shape),))
    if tuple(tensor.shape) != (3, args.image_size, args.image_size):
        raise AssertionError("unexpected transform shape %r" % (tuple(tensor.shape),))

    # Metric sanity check: perfect predictions must give 1.0.
    cm = confusion_matrix([0, 1, 2], [0, 1, 2], 3)
    metrics = classification_metrics(cm)
    if abs(metrics["accuracy"] - 1.0) > 1e-9 or abs(metrics["macro_f1"] - 1.0) > 1e-9:
        raise AssertionError("metric sanity check failed: %r" % metrics)
    print("Metric check: accuracy=1.0, macro_f1=1.0")
    print("All model/transform/metric checks passed.")

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "image_size": args.image_size,
                    "num_classes": args.num_classes,
                    "params": params,
                    "torch": torch.__version__,
                    "torchvision": torchvision.__version__,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("Wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
