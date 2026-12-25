"""Dataset, transforms and manifest utilities."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms

# A simple, documented normalization for images loaded in RGB.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


class ManifestDataset(Dataset):
    """Dataset reading rows with ``path,label`` from a CSV manifest.

    Paths in the CSV can be absolute or relative to ``data_root``.
    """

    def __init__(
        self,
        manifest_path: str,
        data_root: str,
        transform: Optional[Callable] = None,
        num_classes: Optional[int] = None,
        check_files: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.transform = transform
        self.rows: List[Tuple[Path, int]] = []

        if not self.manifest_path.is_file():
            raise FileNotFoundError("Manifest not found: %s" % self.manifest_path)

        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError("Empty manifest: %s" % self.manifest_path)
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            if "path" not in fields or "label" not in fields:
                raise ValueError(
                    "Manifest %s must contain columns 'path' and 'label'; got %r"
                    % (self.manifest_path, reader.fieldnames)
                )
            path_key = fields["path"]
            label_key = fields["label"]
            for line_no, row in enumerate(reader, start=2):
                raw_path = (row.get(path_key) or "").strip()
                raw_label = (row.get(label_key) or "").strip()
                if not raw_path and not raw_label:
                    continue
                if not raw_path or raw_label == "":
                    raise ValueError(
                        "Incomplete row %d in %s: %r"
                        % (line_no, self.manifest_path, row)
                    )
                label = int(raw_label)
                if label < 0 or (num_classes is not None and label >= num_classes):
                    raise ValueError(
                        "Label %d out of range at %s:%d"
                        % (label, self.manifest_path, line_no)
                    )
                image_path = Path(raw_path)
                if not image_path.is_absolute():
                    image_path = self.data_root / image_path
                if check_files and not image_path.is_file():
                    raise FileNotFoundError(
                        "Image listed in %s:%d does not exist: %s"
                        % (self.manifest_path, line_no, image_path)
                    )
                self.rows.append((image_path, label))

        if not self.rows:
            raise ValueError("Manifest contains no rows: %s" % self.manifest_path)

        self.labels = [label for _, label in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label = self.rows[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def class_counts(self) -> Dict[int, int]:
        return dict(sorted(Counter(self.labels).items()))


def build_transforms(image_size: int, train: bool) -> Callable:
    """Return train/eval transforms.

    Horizontal flips are deliberately NOT used: left/right-facing signs and
    symbol orientation are meaningful in traffic-sign recognition.
    """
    if int(image_size) <= 0:
        raise ValueError("image_size must be positive")

    if train:
        return transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.RandomAffine(
                    degrees=10,
                    translate=(0.08, 0.08),
                    scale=(0.9, 1.1),
                ),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02
                ),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
                transforms.RandomErasing(
                    p=0.10, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0
                ),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def limit_per_class(dataset: ManifestDataset, max_per_class: int, seed: int) -> Subset:
    """Deterministically cap each class for quick or small-scale experiments."""
    if int(max_per_class) <= 0:
        raise ValueError("max_per_class must be positive")
    by_class: Dict[int, List[int]] = defaultdict(list)
    for index, label in enumerate(dataset.labels):
        by_class[int(label)].append(index)

    rng = np.random.default_rng(int(seed))
    selected: List[int] = []
    for label in sorted(by_class):
        indices = np.asarray(by_class[label], dtype=np.int64)
        rng.shuffle(indices)
        selected.extend(int(i) for i in indices[: int(max_per_class)])
    selected.sort()
    return Subset(dataset, selected)


def summarize_manifest(
    manifest_path: str,
    data_root: str,
    num_classes: int,
    check_files: bool = False,
) -> Dict[str, object]:
    """Small helper for data audits (used by prepare/sanity scripts)."""
    dataset = ManifestDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        transform=None,
        num_classes=num_classes,
        check_files=check_files,
    )
    counts = dataset.class_counts()
    return {
        "manifest": str(manifest_path),
        "num_images": len(dataset),
        "num_classes_present": len(counts),
        "min_images_per_class": min(counts.values()),
        "max_images_per_class": max(counts.values()),
        "class_counts": counts,
    }
