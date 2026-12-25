#!/usr/bin/env python
"""Evaluate a saved checkpoint on a manifest (default: GTSRB test.csv)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from tsr.data import ManifestDataset, build_transforms
from tsr.engine import evaluate_loader, save_evaluation
from tsr.utils import ensure_dir, load_checkpoint, resolve_device, save_json, seed_worker, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="", help="CSV manifest; default from checkpoint/test.csv")
    parser.add_argument("--data-root", default="", help="根目录；默认读取 checkpoint 配置")
    parser.add_argument("--img-size", type=int, default=0, help="0 表示读取 checkpoint 配置")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--split-name", default="test", help="输出文件前缀，如 test 或 val")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--save-confusion-png", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise SystemExit("Checkpoint not found: %s" % checkpoint_path)

    device = resolve_device(args.device)
    set_seed(0, deterministic=False)
    model, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    model = model.to(device)
    model.eval()

    ckpt_config = checkpoint.get("config", {})
    model_kwargs = checkpoint.get("model_kwargs", {})
    num_classes = int(model_kwargs.get("num_classes", 43))
    image_size = args.img_size or int(ckpt_config.get("img_size", 64))
    data_root = args.data_root or ckpt_config.get("data_root") or str(PROJECT_ROOT / "data" / "raw")
    manifest = (
        args.manifest
        or ckpt_config.get("test_csv")
        or str(PROJECT_ROOT / "data" / "gtsrb" / "test.csv")
    )
    output_dir = args.output_dir or str(checkpoint_path.parent)
    ensure_dir(output_dir)

    print("Checkpoint: %s" % checkpoint_path)
    print("Model: %s | epoch: %s" % (checkpoint.get("model_name"), checkpoint.get("epoch")))
    print("Device: %s | image size: %d | data root: %s" % (device, image_size, data_root))
    print("Manifest: %s" % manifest)

    dataset = ManifestDataset(
        manifest,
        data_root,
        transform=build_transforms(image_size, train=False),
        num_classes=num_classes,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )
    criterion = nn.CrossEntropyLoss()
    result = evaluate_loader(
        model,
        loader,
        criterion,
        device,
        num_classes,
        use_amp=bool(args.amp and device.type == "cuda"),
    )
    paths = save_evaluation(
        output_dir,
        args.split_name,
        result,
        num_classes,
        save_confusion_png=args.save_confusion_png,
    )
    print(
        "Eval | loss %.4f | acc %.2f%% | macroF1 %.2f%% | weightedF1 %.2f%%"
        % (
            result["loss"],
            result["accuracy"] * 100.0,
            result["macro_f1"] * 100.0,
            result["weighted_f1"] * 100.0,
        )
    )
    print("Saved: %s" % paths["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
