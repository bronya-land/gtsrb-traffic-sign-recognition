#!/usr/bin/env python
"""Train TSR models (including SE/CBAM variants) on GTSRB manifests."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from tsr.data import ManifestDataset, build_transforms, limit_per_class
from tsr.engine import evaluate_loader, save_evaluation
from tsr.models import (
    MODEL_DESCRIPTIONS,
    MODEL_REGISTRY,
    build_model,
    canonical_model_name,
    count_parameters,
)
from tsr.utils import (
    ensure_dir,
    load_checkpoint,
    resolve_device,
    save_json,
    seed_worker,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="tsr_base",
        help="tsr_base | tsr_ms | tsr_se | tsr_cbam | tsr_cbam_channel | "
        "tsr_cbam_spatial | tsr_cbam_stage4 | tsr_cbam_stage34 或规范名",
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--train-csv", default=str(PROJECT_ROOT / "data" / "gtsrb" / "train.csv"))
    parser.add_argument("--val-csv", default=str(PROJECT_ROOT / "data" / "gtsrb" / "val.csv"))
    parser.add_argument("--test-csv", default=str(PROJECT_ROOT / "data" / "gtsrb" / "test.csv"))
    parser.add_argument("--num-classes", type=int, default=43)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--scheduler", choices=("cosine", "step", "none"), default="cosine")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument(
        "--attention-reduction",
        "--cbam-reduction",
        dest="cbam_reduction",
        type=int,
        default=16,
        help="SE/CBAM 瓶颈缩减比例（默认 16；旧参数名 --cbam-reduction 保留）",
    )
    parser.add_argument("--widths", type=int, nargs=4, default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="在 CUDA 上启用混合精度")
    parser.add_argument("--deterministic", action="store_true", help="尽量固定 CUDA/cuDNN 行为")
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--selection-metric", choices=("accuracy", "macro_f1"), default="accuracy")
    parser.add_argument("--train-subset-per-class", type=int, default=0)
    parser.add_argument("--val-subset-per-class", type=int, default=0)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--save-confusion-png", action="store_true")
    parser.add_argument("--output-dir", default="")
    return parser.parse_args()


def _loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    args: argparse.Namespace,
    device: torch.device,
    generator: torch.Generator = None,
    drop_last: bool = False,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker if args.num_workers > 0 else None,
        "persistent_workers": args.num_workers > 0,
        "drop_last": drop_last,
    }
    if generator is not None:
        kwargs["generator"] = generator
    return DataLoader(**kwargs)


def _headline(result: Dict) -> Dict:
    return {
        key: value
        for key, value in result.items()
        if key not in ("confusion_matrix", "per_class", "logits", "targets")
    }


def main() -> int:
    args = parse_args()
    canonical = canonical_model_name(args.model)
    if canonical not in MODEL_REGISTRY:
        raise SystemExit("Unsupported model: %s" % canonical)
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 (BatchNorm training)")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if not (args.train_csv and args.val_csv):
        raise SystemExit("--train-csv and --val-csv are required")

    if not args.output_dir:
        args.output_dir = str(PROJECT_ROOT / "runs" / ("%s_s%d" % (args.model, args.seed)))
    output_dir = ensure_dir(args.output_dir)

    set_seed(args.seed, deterministic=args.deterministic)
    device = resolve_device(args.device)
    if device.type == "cuda" and not args.deterministic:
        torch.backends.cudnn.benchmark = True
    use_amp = bool(args.amp and device.type == "cuda")

    print("Device: %s" % device)
    if device.type == "cuda":
        print("GPU: %s" % torch.cuda.get_device_name(device))
    print("Model: %s -- %s" % (canonical, MODEL_DESCRIPTIONS[canonical]))

    train_transform = build_transforms(args.img_size, train=True)
    eval_transform = build_transforms(args.img_size, train=False)

    train_dataset = ManifestDataset(
        args.train_csv,
        args.data_root,
        transform=train_transform,
        num_classes=args.num_classes,
    )
    val_dataset = ManifestDataset(
        args.val_csv,
        args.data_root,
        transform=eval_transform,
        num_classes=args.num_classes,
    )
    if args.train_subset_per_class > 0:
        train_dataset = limit_per_class(train_dataset, args.train_subset_per_class, args.seed)
    if args.val_subset_per_class > 0:
        val_dataset = limit_per_class(val_dataset, args.val_subset_per_class, args.seed)
    if len(train_dataset) < 2:
        raise SystemExit("Training set must contain at least two images")
    if len(val_dataset) < 1:
        raise SystemExit("Validation set must contain at least one image")

    train_loader = _loader(
        train_dataset,
        args.batch_size,
        True,
        args,
        device,
        generator=torch.Generator().manual_seed(args.seed),
        # Dropping one sample is only needed when the final batch has size 1
        # (BatchNorm cannot train on a single image).
        drop_last=(
            len(train_dataset) > args.batch_size
            and len(train_dataset) % args.batch_size == 1
        ),
    )
    val_batch_size = max(256, args.batch_size)
    val_loader = _loader(val_dataset, val_batch_size, False, args, device)

    model = build_model(
        canonical,
        num_classes=args.num_classes,
        widths=args.widths,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        cbam_reduction=args.cbam_reduction,
    ).to(device)
    num_params = count_parameters(model)
    print("Parameters: %s" % format(num_params, ","))
    print("Train images: %d | Val images: %d" % (len(train_dataset), len(val_dataset)))
    print("Output dir: %s" % output_dir)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
    eval_criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
            nesterov=True,
        )

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs)
        )
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, args.epochs // 3), gamma=0.1
        )
    else:
        scheduler = None

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    save_json(
        output_dir / "config.json",
        {
            **vars(args),
            "canonical_model": canonical,
            "num_params": num_params,
            "resolved_device": str(device),
        },
    )

    history_path = output_dir / "history.csv"
    history_file = history_path.open("w", encoding="utf-8", newline="")
    history_writer = csv.writer(history_file)
    history_writer.writerow(
        [
            "epoch",
            "lr",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "val_macro_f1",
            "val_weighted_f1",
            "epoch_time_sec",
        ]
    )
    history_file.flush()

    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    best_score = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        progress = tqdm(
            train_loader,
            desc="Epoch %d/%d" % (epoch, args.epochs),
            leave=False,
            dynamic_ncols=True,
        )
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                loss = train_criterion(logits, labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            train_loss_sum += loss.item() * batch_size
            train_total += batch_size
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            progress.set_postfix(
                loss="%.4f" % (loss.item()),
                acc="%.2f%%" % (100.0 * train_correct / max(1, train_total)),
            )

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_result = evaluate_loader(
            model, val_loader, eval_criterion, device, args.num_classes, use_amp=False
        )
        val_score = float(val_result[args.selection_metric])
        epoch_seconds = time.perf_counter() - started

        history_writer.writerow(
            [
                epoch,
                "%.8f" % optimizer.param_groups[0]["lr"],
                "%.6f" % train_loss,
                "%.6f" % train_acc,
                "%.6f" % val_result["loss"],
                "%.6f" % val_result["accuracy"],
                "%.6f" % val_result["macro_f1"],
                "%.6f" % val_result["weighted_f1"],
                "%.2f" % epoch_seconds,
            ]
        )
        history_file.flush()

        checkpoint = {
            "model_name": canonical,
            "model_kwargs": {
                "num_classes": args.num_classes,
                "widths": list(args.widths),
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "cbam_reduction": args.cbam_reduction,
            },
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_metrics": _headline(val_result),
            "config": vars(args),
        }
        torch.save(checkpoint, last_path)

        improved = val_score > best_score + 1e-12
        if improved:
            best_score = val_score
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1

        marker = "*" if improved else " "
        print(
            "%s Epoch %03d | lr %.2e | train loss %.4f acc %.2f%% | "
            "val loss %.4f acc %.2f%% macroF1 %.2f%% | %.1fs"
            % (
                marker,
                epoch,
                optimizer.param_groups[0]["lr"],
                train_loss,
                train_acc * 100.0,
                val_result["loss"],
                val_result["accuracy"] * 100.0,
                val_result["macro_f1"] * 100.0,
                epoch_seconds,
            ),
            flush=True,
        )

        if scheduler is not None:
            scheduler.step()

        if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
            stopped_early = True
            print(
                "Early stopping at epoch %d (best epoch %d, %s %.4f)"
                % (epoch, best_epoch, args.selection_metric, best_score)
            )
            break

    history_file.close()

    if not best_path.is_file():
        raise RuntimeError("Training did not produce %s" % best_path)

    print("Loading best checkpoint (epoch %d, %s=%.4f) for final evaluation"
          % (best_epoch, args.selection_metric, best_score))
    best_model, best_checkpoint = load_checkpoint(best_path, device="cpu")
    best_model = best_model.to(device)
    val_final = evaluate_loader(
        best_model, val_loader, eval_criterion, device, args.num_classes, use_amp=False
    )
    val_paths = save_evaluation(
        output_dir,
        "val",
        val_final,
        args.num_classes,
        save_confusion_png=args.save_confusion_png,
    )

    test_final = None
    test_paths = {}
    if not args.skip_test and Path(args.test_csv).is_file():
        try:
            test_dataset = ManifestDataset(
                args.test_csv,
                args.data_root,
                transform=eval_transform,
                num_classes=args.num_classes,
            )
        except ValueError as exc:
            print("Skipping test set: %s" % exc)
            test_dataset = None
        if test_dataset is not None and len(test_dataset) > 0:
            test_loader = _loader(test_dataset, val_batch_size, False, args, device)
            test_final = evaluate_loader(
                best_model, test_loader, eval_criterion, device, args.num_classes, use_amp=False
            )
            test_paths = save_evaluation(
                output_dir,
                "test",
                test_final,
                args.num_classes,
                save_confusion_png=args.save_confusion_png,
            )
            print(
                "Test | loss %.4f | acc %.2f%% | macroF1 %.2f%% | weightedF1 %.2f%%"
                % (
                    test_final["loss"],
                    test_final["accuracy"] * 100.0,
                    test_final["macro_f1"] * 100.0,
                    test_final["weighted_f1"] * 100.0,
                )
            )
    else:
        print("No test manifest found (or --skip-test); skipped test evaluation.")

    summary = {
        "model": canonical,
        "seed": args.seed,
        "num_params": num_params,
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_val_score": best_score,
        "stopped_early": stopped_early,
        "config": vars(args),
        "best_val": _headline(val_final),
        "test": _headline(test_final) if test_final is not None else None,
        "val_outputs": val_paths,
        "test_outputs": test_paths,
        "best_checkpoint": str(best_path),
    }
    save_json(output_dir / "run_summary.json", summary)
    print("Saved outputs to %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
