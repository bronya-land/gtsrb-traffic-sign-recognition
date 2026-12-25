#!/usr/bin/env python
"""Audit the real GTSRB manifests and the sample -> model path.

Checks:
    1. manifest sizes and 43-class coverage;
    2. train/val/test disjointness and every listed file exists;
    3. test labels against the official GT-final_test.csv;
    4. a per-class image sample opens and decodes with PIL;
    5. one real training batch passes through the baseline model on the
       selected device.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tsr.data import ManifestDataset, build_transforms
from tsr.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", default="data/gtsrb")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--num-classes", type=int, default=43)
    parser.add_argument("--sample-per-class", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="0 is the safest on Windows; multiprocessing can need named pipes")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_manifest(path: Path) -> List[Tuple[str, int]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(row["path"], int(row["label"])) for row in rows]


def main() -> int:
    args = parse_args()
    manifest_dir = Path(args.manifests).resolve()
    data_root = Path(args.data_root).resolve()
    splits: Dict[str, List[Tuple[str, int]]] = {
        name: read_manifest(manifest_dir / ("%s.csv" % name))
        for name in ("train", "val", "test")
    }

    labels = set(range(args.num_classes))
    paths: Dict[str, set] = {}
    for name, rows in splits.items():
        counts = Counter(label for _, label in rows)
        missing_classes = labels - set(counts)
        if missing_classes:
            raise SystemExit("%s missing classes: %s" % (name, sorted(missing_classes)))
        bad_labels = [label for label in counts if not 0 <= label < args.num_classes]
        if bad_labels:
            raise SystemExit("%s has out-of-range labels: %s" % (name, bad_labels))
        paths[name] = {path for path, _ in rows}
        print("%-5s rows=%5d classes=%2d per-class range=%d..%d"
              % (name, len(rows), len(counts), min(counts.values()), max(counts.values())),
              flush=True)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = paths[left] & paths[right]
        if overlap:
            raise SystemExit("%s/%s overlap: %d files, e.g. %s"
                             % (left, right, len(overlap), sorted(overlap)[:3]))

    for name, rows in splits.items():
        missing = [path for path, _ in rows if not (data_root / path).is_file()]
        if missing:
            raise SystemExit("%s has %d missing files, e.g. %s"
                             % (name, len(missing), missing[:3]))
        print("%-5s all %d manifest paths exist" % (name, len(rows)), flush=True)

    gt_path = data_root / "GTSRB" / "GT-final_test.csv"
    with gt_path.open("r", encoding="utf-8-sig", newline="") as handle:
        gt = {row["Filename"]: int(row["ClassId"]) for row in csv.DictReader(handle, delimiter=";")}
    mismatches = [
        (path, label, gt.get(Path(path).name))
        for path, label in splits["test"]
        if gt.get(Path(path).name) != label
    ]
    if mismatches:
        raise SystemExit("test label mismatches: %s" % mismatches[:5])
    print("test labels match GT-final_test.csv (%d files)" % len(splits["test"]), flush=True)

    rng = random.Random(args.seed)
    by_class: Dict[int, List[str]] = defaultdict(list)
    for name, rows in splits.items():
        for path, label in rows:
            by_class[label].append(path)
    checked = 0
    for label in range(args.num_classes):
        images = by_class[label]
        for relative in rng.sample(images, min(args.sample_per_class, len(images))):
            path = data_root / relative
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
                if image.mode not in ("RGB", "L", "P"):
                    raise SystemExit("unexpected mode %s: %s" % (image.mode, path))
            checked += 1
    print("sampled images readable: %d (up to %d per class)"
          % (checked, args.sample_per_class), flush=True)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    train_ds = ManifestDataset(
        str(manifest_dir / "train.csv"),
        str(data_root),
        transform=build_transforms(64, train=True),
        num_classes=args.num_classes,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    model = build_model("tsr_base", num_classes=args.num_classes).to(device).eval()
    images, targets = next(iter(loader))
    with torch.no_grad():
        logits = model(images.to(device))
    if tuple(logits.shape) != (args.batch_size, args.num_classes):
        raise SystemExit("unexpected logits shape: %r" % (tuple(logits.shape),))
    print("sample batch %r through %s on %s: OK"
          % (tuple(images.shape), type(model).__name__, device), flush=True)

    summary = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "num_classes": args.num_classes,
        "images_sampled": checked,
        "device": str(device),
        "torch": torch.__version__,
    }
    print("dataset summary: %s" % summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
