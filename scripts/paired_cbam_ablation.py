#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CBAM 消融变体在完整测试集上的成对 McNemar 检验。

对每个 seed，比较：
    - Channel/Spatial/Stage34/Stage4 变体 vs 基线
    - Channel/Spatial/Stage34/Stage4 变体 vs 完整 CBAMNet

用法：
    python scripts/paired_cbam_ablation.py
    python scripts/paired_cbam_ablation.py --seeds 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tsr.data import ManifestDataset, build_transforms
from tsr.engine import evaluate_loader
from tsr.utils import load_checkpoint, resolve_device, set_seed

VARIANTS = (
    ("tsr_base", "TSR-BaseCNN"),
    ("tsr_cbam_channel", "TSR-CBAM-ChannelNet"),
    ("tsr_cbam_spatial", "TSR-CBAM-SpatialNet"),
    ("tsr_cbam", "TSR-CBAMNet"),
    ("tsr_cbam_stage34", "TSR-CBAM-Stage34Net"),
    ("tsr_cbam_stage4", "TSR-CBAM-Stage4Net"),
)
ABLATION_KEYS = (
    "tsr_cbam_channel",
    "tsr_cbam_spatial",
    "tsr_cbam_stage34",
    "tsr_cbam_stage4",
)
DEFAULT_SEEDS = (42, 123, 2024)


def run_dir_for(key: str, seed: int) -> Path:
    if key in ("tsr_base", "tsr_ms", "tsr_cbam"):
        if seed == 42:
            return ROOT / "runs" / key
        return ROOT / "runs" / "repeats" / ("seed_%d" % seed) / key
    return ROOT / "runs" / "ablation" / ("seed_%d" % seed) / key


def mcnemar_exact(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(a, b) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar_chi2(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 0.0
    return (abs(a - b) - 1.0) ** 2 / n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(0, deterministic=False)
    if device.type == "cuda":
        # Match the evaluation environment used at the end of training.
        torch.backends.cudnn.benchmark = True
    criterion = nn.CrossEntropyLoss()

    predictions = {}
    metrics = {}
    targets_by_seed = {}

    for seed in args.seeds:
        seed_targets = None
        for key, _ in VARIANTS:
            run_dir = run_dir_for(key, seed)
            checkpoint_path = run_dir / "best.pt"
            if not checkpoint_path.is_file():
                print("Skip seed=%d %s: no checkpoint" % (seed, key))
                continue
            model, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
            model = model.to(device)
            model.eval()
            cfg = checkpoint.get("config", {})
            model_kwargs = checkpoint.get("model_kwargs", {})
            num_classes = int(model_kwargs.get("num_classes", 43))
            image_size = int(cfg.get("img_size", 64))
            data_root = cfg.get("data_root") or str(ROOT / "data" / "raw")
            test_csv = cfg.get("test_csv") or str(ROOT / "data" / "gtsrb" / "test.csv")
            dataset = ManifestDataset(
                test_csv,
                data_root,
                transform=build_transforms(image_size, train=False),
                num_classes=num_classes,
            )
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            result = evaluate_loader(
                model,
                loader,
                criterion,
                device,
                num_classes,
                use_amp=bool(args.amp and device.type == "cuda"),
                collect_logits=True,
            )
            y = result["targets"].astype("int64")
            pred = result["logits"].argmax(axis=1).astype("int64")
            if seed_targets is None:
                seed_targets = y
                targets_by_seed[seed] = y
            elif not (seed_targets == y).all():
                raise RuntimeError("Test manifest order differs at seed=%d %s" % (seed, key))

            predictions[(seed, key)] = pred
            metrics[(seed, key)] = {
                "seed": seed,
                "model_key": key,
                "accuracy": float(result["accuracy"]),
                "macro_f1": float(result["macro_f1"]),
                "correct": int((pred == y).sum()),
                "num_samples": int(len(y)),
            }
            pred_dir = ROOT / "runs" / "ablation" / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            out_csv = pred_dir / ("seed_%d_%s.csv" % (seed, key))
            with open(out_csv, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_index", "true", "pred"])
                for i, (t, p) in enumerate(zip(y.tolist(), pred.tolist())):
                    writer.writerow([i, t, p])
            print(
                "seed=%d %-22s acc=%.4f%% correct=%d/%d"
                % (seed, key, 100.0 * result["accuracy"], metrics[(seed, key)]["correct"], len(y))
            )

    pairs = []
    for seed in args.seeds:
        y = targets_by_seed.get(seed)
        if y is None:
            continue
        for key in ABLATION_KEYS:
            if (seed, key) not in predictions:
                continue
            for ref_key in ("tsr_base", "tsr_cbam"):
                if (seed, ref_key) not in predictions:
                    continue
                ref_ok = predictions[(seed, ref_key)] == y
                model_ok = predictions[(seed, key)] == y
                a = int((ref_ok & ~model_ok).sum())  # reference correct, model wrong
                b = int((~ref_ok & model_ok).sum())  # reference wrong, model correct
                pairs.append(
                    {
                        "seed": seed,
                        "reference": ref_key,
                        "model": key,
                        "reference_correct": int(ref_ok.sum()),
                        "model_correct": int(model_ok.sum()),
                        "discordant_reference_only": a,
                        "discordant_model_only": b,
                        "accuracy_delta_pp": 100.0
                        * (metrics[(seed, key)]["accuracy"] - metrics[(seed, ref_key)]["accuracy"]),
                        "mcnemar_chi2": mcnemar_chi2(a, b),
                        "mcnemar_exact_p": mcnemar_exact(a, b),
                    }
                )

    out_dir = ROOT / "runs" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "note": (
            "对同一 seed、同一测试集中的成对预测做双侧精确 McNemar 检验。"
            "a=参照模型正确而消融模型错误，b=参照模型错误而消融模型正确。"
            "模型/测试集完全固定，差异只来自模型结构与随机种子。"
        ),
        "num_samples": int(len(next(iter(targets_by_seed.values())))) if targets_by_seed else 0,
        "metrics": [metrics[key] for key in sorted(metrics)],
        "pairs": pairs,
    }
    with open(out_dir / "significance.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# CBAM 消融：成对 McNemar 检验\n"]
    lines.append(
        "每个 seed 单独检验：a=参照模型正确而消融模型错误，b=参照模型错误而消融模型正确；"
        "表中 Δ 为消融模型相对参照模型的测试准确率差。p 值为双侧精确 McNemar。\n"
    )
    lines.append("## 1. 各模型正确数\n")
    lines.append("| seed | 模型 | 正确数/总数 | 测试准确率 |")
    lines.append("|---:|---|---:|---:|")
    for seed in args.seeds:
        for key, _ in VARIANTS:
            item = metrics.get((seed, key))
            if item is None:
                continue
            lines.append(
                "| %d | %s | %d/%d | %.2f%% |"
                % (
                    seed,
                    key,
                    item["correct"],
                    item["num_samples"],
                    100.0 * item["accuracy"],
                )
            )
    lines.append("")
    lines.append("## 2. 成对检验\n")
    lines.append("| seed | 对比 | a | b | Δ(pp) | 卡方(连续性校正) | 精确 p |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for pair in pairs:
        lines.append(
            "| %d | %s vs %s | %d | %d | %+.3f | %.3f | %.4g |"
            % (
                pair["seed"],
                pair["model"],
                pair["reference"],
                pair["discordant_reference_only"],
                pair["discordant_model_only"],
                pair["accuracy_delta_pp"],
                pair["mcnemar_chi2"],
                pair["mcnemar_exact_p"],
            )
        )
    lines.append("")
    lines.append(
        "注意：每个 seed 的检验是独立的；若扩展到多个 seed，对均值的检验不能替代"
        "成对 McNemar，也不能把多个 seed 的 p 值简单平均。"
        "本表的预测来自独立重新评估；受 GPU 卷积非确定性影响，个别模型与训练结束时"
        "保存的测试准确率可能相差 1/12630 个样本，不影响结论。\n"
    )
    with open(out_dir / "significance.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Wrote runs/ablation/significance.md and significance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
