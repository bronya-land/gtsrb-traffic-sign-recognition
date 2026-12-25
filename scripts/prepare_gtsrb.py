#!/usr/bin/env python
"""Prepare GTSRB (official or Kaggle layout) into CSV manifests.

Expected official archive contents (all extracted under --raw-dir):
    GTSRB/Training/00000/*.ppm
    GTSRB/Final_Test/Images/*.ppm
    GTSRB/GT-final_test.csv

The script also accepts a Kaggle-style layout with Train/<class_id>/*.png,
Test/*.png and Test.csv, because the test CSV supplies the ground-truth labels.

Outputs (default data/gtsrb):
    train.csv, val.csv, test.csv  with columns path,label
    split_summary.json

The paths in the CSV are relative to --raw-dir, so train.py must be given
--data-root equal to the same --raw-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMAGE_EXTS = {".ppm", ".png", ".jpg", ".jpeg", ".bmp"}
CLASS_DIR_RE = re.compile(r"^\d{1,5}$")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(project_root / "data" / "raw"))
    parser.add_argument("--out-dir", default=str(project_root / "data" / "gtsrb"))
    parser.add_argument("--num-classes", type=int, default=43)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-missing-test",
        action="store_true",
        help="写一个空 test.csv；只下载了训练集时使用",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="不自动解压 --raw-dir 下的 zip（适用于已手动解压）",
    )
    return parser.parse_args()


def extract_archives(raw_dir: Path) -> List[str]:
    """Extract top-level zip archives once, tracked by name and size."""
    marker = raw_dir / ".extracted.json"
    done: Dict[str, bool] = {}
    if marker.is_file():
        try:
            done = json.loads(marker.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            done = {}

    extracted: List[str] = []
    for archive in sorted(raw_dir.glob("*.zip")):
        key = "%s:%d" % (archive.name, archive.stat().st_size)
        if done.get(key):
            continue
        print("Extracting %s ..." % archive.name)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(raw_dir)
        done[key] = True
        extracted.append(archive.name)
    marker.write_text(json.dumps(done, indent=2), encoding="utf-8")
    return extracted


def _field_lookup(fieldnames: List[str]) -> Dict[str, str]:
    return {name.strip().lower(): name for name in fieldnames if name}


def _first_field(fields: Dict[str, str], candidates: Tuple[str, ...]) -> Optional[str]:
    for candidate in candidates:
        if candidate in fields:
            return fields[candidate]
    return None


def read_test_csv(path: Path, num_classes: int) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Return (path_map, basename_map); both keys are lower-case normalized."""
    raw_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    lines = [line for line in raw_lines if line.strip() and not line.lstrip().startswith("#")]
    if len(lines) < 2:
        return {}, {}
    header = lines[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(lines, delimiter=delimiter, skipinitialspace=True)
    if not reader.fieldnames:
        return {}, {}
    fields = _field_lookup(reader.fieldnames)
    file_field = _first_field(fields, ("filename", "path", "file", "image"))
    label_field = _first_field(fields, ("classid", "class_id", "label", "class", "target"))
    if file_field is None or label_field is None:
        return {}, {}

    path_map: Dict[str, int] = {}
    name_map: Dict[str, int] = {}
    for row in reader:
        file_value = (row.get(file_field) or "").strip().replace("\\", "/")
        label_value = (row.get(label_field) or "").strip()
        if not file_value or not label_value:
            continue
        try:
            label = int(label_value)
        except ValueError:
            continue
        if label < 0 or label >= num_classes:
            continue
        path_map[file_value.lstrip("./").lower()] = label
        path_map[file_value.lower()] = label
        name_map[Path(file_value).name.lower()] = label
    return path_map, name_map


def collect_test_maps(raw_dir: Path, num_classes: int) -> Tuple[Dict[str, int], Dict[str, int]]:
    path_map: Dict[str, int] = {}
    name_map: Dict[str, int] = {}
    candidates = [
        p
        for p in raw_dir.rglob("*.csv")
        if p.is_file()
        and "test" in p.name.lower()
        and "train" not in p.name.lower()
    ]
    for csv_path in sorted(candidates):
        p_map, n_map = read_test_csv(csv_path, num_classes)
        if p_map or n_map:
            print("Test labels loaded from %s" % csv_path)
        path_map.update(p_map)
        name_map.update(n_map)
    return path_map, name_map


def has_test_component(relative_path: Path) -> bool:
    return any("test" in part.lower() for part in relative_path.parts[:-1])


def find_class_label(relative_path: Path, num_classes: int) -> Optional[int]:
    for part in reversed(relative_path.parts[:-1]):
        if CLASS_DIR_RE.fullmatch(part):
            label = int(part)
            if 0 <= label < num_classes:
                return label
    return None


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not raw_dir.is_dir():
        raise SystemExit("raw-dir not found: %s" % raw_dir)
    if not (0.0 < args.val_ratio < 1.0):
        raise SystemExit("--val-ratio must be between 0 and 1")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_extract:
        extracted = extract_archives(raw_dir)
        if extracted:
            print("Extracted: %s" % ", ".join(extracted))

    test_path_map, test_name_map = collect_test_maps(raw_dir, args.num_classes)

    train_items: List[Tuple[Path, int]] = []
    test_items: List[Tuple[Path, int]] = []
    unmatched_test: List[Path] = []
    unlabeled_train: List[Path] = []

    for image_path in sorted(raw_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        relative = image_path.relative_to(raw_dir)
        relative_text = relative.as_posix().lower()
        name = image_path.name.lower()

        if has_test_component(relative):
            if relative_text in test_path_map:
                label = test_path_map[relative_text]
            elif name in test_name_map:
                label = test_name_map[name]
            elif name in test_path_map:
                label = test_path_map[name]
            else:
                unmatched_test.append(image_path)
                continue
            test_items.append((image_path, int(label)))
            continue

        label = find_class_label(relative, args.num_classes)
        if label is None:
            unlabeled_train.append(image_path)
            continue
        train_items.append((image_path, int(label)))

    if not train_items:
        raise SystemExit(
            "No labeled training images found under %s. "
            "Expected Training/00000/*.ppm or Train/00000/*.png." % raw_dir
        )
    if not test_items and not args.allow_missing_test:
        raise SystemExit(
            "No labeled test images found. Download/extract the test images and "
            "GT-final_test.csv (or Test.csv), or pass --allow-missing-test."
        )

    by_class: Dict[int, List[Path]] = defaultdict(list)
    for image_path, label in train_items:
        by_class[label].append(image_path)

    rng = random.Random(args.seed)
    train_rows: List[Tuple[Path, int]] = []
    val_rows: List[Tuple[Path, int]] = []
    for label in sorted(by_class):
        images = sorted(by_class[label], key=lambda p: str(p).lower())
        rng.shuffle(images)
        n_val = int(round(len(images) * args.val_ratio))
        if len(images) >= 2:
            n_val = max(1, min(n_val, len(images) - 1))
        else:
            n_val = 0
        val_rows.extend((image_path, label) for image_path in images[:n_val])
        train_rows.extend((image_path, label) for image_path in images[n_val:])

    def write_manifest(path: Path, rows: List[Tuple[Path, int]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "label"])
            for image_path, label in sorted(rows, key=lambda row: str(row[0]).lower()):
                writer.writerow([image_path.relative_to(raw_dir).as_posix(), label])

    write_manifest(out_dir / "train.csv", train_rows)
    write_manifest(out_dir / "val.csv", val_rows)
    write_manifest(out_dir / "test.csv", test_items)

    summary = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "num_classes": args.num_classes,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "test_images": len(test_items),
        "train_per_class": dict(sorted(Counter(label for _, label in train_rows).items())),
        "val_per_class": dict(sorted(Counter(label for _, label in val_rows).items())),
        "test_per_class": dict(sorted(Counter(label for _, label in test_items).items())),
        "train_unlabeled_skipped": len(unlabeled_train),
        "test_without_label_skipped": len(unmatched_test),
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("")
    print("Manifest summary")
    print("  raw dir : %s" % raw_dir)
    print("  out dir : %s" % out_dir)
    print("  train   : %d images (per class: %d..%d)"
          % (
              len(train_rows),
              min(Counter(label for _, label in train_rows).values())
              if train_rows else 0,
              max(Counter(label for _, label in train_rows).values())
              if train_rows else 0,
          ))
    print("  val     : %d images" % len(val_rows))
    print("  test    : %d images" % len(test_items))
    if unlabeled_train:
        print("  WARNING : skipped %d labeled-format unmatched images" % len(unlabeled_train))
    if unmatched_test:
        print("  WARNING : skipped %d test-path images without labels" % len(unmatched_test))
    print("  test.csv written; train.py can now use --data-root %s" % raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
