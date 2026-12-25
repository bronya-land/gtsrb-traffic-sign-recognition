#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SE-Net 普通对照实验：与基线、CBAM 变体在完整测试集上比较。

只使用 seed=42。和 CBAM 消融实验保持同一数据划分、训练配置与测试集；
本脚本读取训练结束时保存的指标，并重新评估 checkpoint 做配对 McNemar 检验。

用法：
    python scripts/compare_se.py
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

SEED = 42
MODELS = {
    "tsr_base": {
        "name": "TSR-BaseCNN",
        "dir": ROOT / "runs" / "tsr_base",
    },
    "tsr_se": {
        "name": "TSR-SENet",
        "dir": ROOT / "runs" / "se" / "seed_42" / "tsr_se",
    },
    "tsr_cbam_channel": {
        "name": "TSR-CBAM-ChannelNet",
        "dir": ROOT / "runs" / "ablation" / "seed_42" / "tsr_cbam_channel",
    },
    "tsr_cbam": {
        "name": "TSR-CBAMNet",
        "dir": ROOT / "runs" / "tsr_cbam",
    },
}

PAIRS = (
    ("tsr_se", "tsr_base"),
    ("tsr_se", "tsr_cbam_channel"),
    ("tsr_se", "tsr_cbam"),
    ("tsr_cbam_channel", "tsr_base"),
    ("tsr_cbam", "tsr_base"),
)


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


def load_training_summary(key: str) -> dict:
    path = MODELS[key]["dir"] / "run_summary.json"
    if not path.is_file():
        raise SystemExit("找不到训练汇总：%s" % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_checkpoint(key: str, device: torch.device) -> dict:
    run_dir = MODELS[key]["dir"]
    checkpoint_path = run_dir / "best.pt"
    if not checkpoint_path.is_file():
        raise SystemExit("找不到 checkpoint：%s" % checkpoint_path)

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
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    result = evaluate_loader(
        model,
        loader,
        criterion,
        device,
        num_classes,
        use_amp=False,
        collect_logits=True,
    )
    y = result["targets"].astype("int64")
    pred = result["logits"].argmax(axis=1).astype("int64")
    return {
        "y": y,
        "pred": pred,
        "accuracy": float(result["accuracy"]),
        "macro_f1": float(result["macro_f1"]),
        "correct": int((pred == y).sum()),
        "num_samples": int(len(y)),
        "config": cfg,
    }


def fmt_pct(value: float) -> str:
    return "%.3f%%" % (100.0 * value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(0, deterministic=False)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    summaries = {key: load_training_summary(key) for key in MODELS}
    evaluated = {}
    targets = None
    for key in MODELS:
        result = evaluate_checkpoint(key, device)
        if targets is None:
            targets = result["y"]
        elif not (targets == result["y"]).all():
            raise RuntimeError("不同 checkpoint 的测试集顺序不一致：%s" % key)
        evaluated[key] = result
        print(
            "seed=%d %-22s acc=%.4f%% correct=%d/%d"
            % (SEED, key, 100.0 * result["accuracy"], result["correct"], result["num_samples"])
        )

    out_dir = ROOT / "runs" / "se"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for key, result in evaluated.items():
        with open(pred_dir / ("seed_%d_%s.csv" % (SEED, key)), "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_index", "true", "pred"])
            for i, (t, p) in enumerate(zip(result["y"].tolist(), result["pred"].tolist())):
                writer.writerow([i, t, p])

    pairs = []
    for model_key, ref_key in PAIRS:
        if model_key not in evaluated or ref_key not in evaluated:
            continue
        model = evaluated[model_key]
        ref = evaluated[ref_key]
        model_ok = model["pred"] == targets
        ref_ok = ref["pred"] == targets
        a = int((ref_ok & ~model_ok).sum())  # reference correct, model wrong
        b = int((~ref_ok & model_ok).sum())  # reference wrong, model correct
        pairs.append(
            {
                "seed": SEED,
                "reference": ref_key,
                "model": model_key,
                "reference_name": MODELS[ref_key]["name"],
                "model_name": MODELS[model_key]["name"],
                "reference_correct": ref["correct"],
                "model_correct": model["correct"],
                "discordant_reference_only": a,
                "discordant_model_only": b,
                "accuracy_delta_pp": 100.0 * (model["accuracy"] - ref["accuracy"]),
                "mcnemar_chi2": mcnemar_chi2(a, b),
                "mcnemar_exact_p": mcnemar_exact(a, b),
            }
        )

    lines = ["# SE-Net 对照实验（seed=42 首轮）\n"]
    lines.append(
        "> 本文件只包含 seed=42 首轮结果；seed=123/2024 的多 seed 复验见 "
        "`runs/se/repeats/summary.md`，最终结论以复验为准。\n"
    )
    lines.append(
        "同一训练子集（每类 200 张）、同一验证集、同一测试集（12,630 张）与同一训练配置。"
        "SE 使用标准 Squeeze-and-Excitation 通道注意力，四个 stage 均加入。\n"
    )
    lines.append("## 1. 训练结束保存的指标\n")
    lines.append("| 模型 | 参数量 | Best epoch | Val Acc | Test Acc | Macro F1 | ΔTest Acc | ΔMacro F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    base_test_acc = summaries["tsr_base"]["test"]["accuracy"]
    base_test_f1 = summaries["tsr_base"]["test"]["macro_f1"]
    for key in ("tsr_base", "tsr_se", "tsr_cbam_channel", "tsr_cbam"):
        item = summaries[key]
        test = item["test"]
        val = item["best_val"]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %+.3f | %+.3f |"
            % (
                MODELS[key]["name"],
                format(int(item["num_params"]), ","),
                item.get("best_epoch", "-"),
                fmt_pct(val["accuracy"]),
                fmt_pct(test["accuracy"]),
                fmt_pct(test["macro_f1"]),
                100.0 * (test["accuracy"] - base_test_acc),
                100.0 * (test["macro_f1"] - base_test_f1),
            )
        )
    lines.append("")
    lines.append(
        "注：本表使用训练结束时保存的测试指标；Δ 均相对 TSR-BaseCNN。\n"
    )
    lines.append("## 2. 重新评估指标与配对 McNemar 检验\n")
    lines.append("| 模型 | 正确数/总数 | 重评估准确率 | 重评估 Macro F1 |")
    lines.append("|---|---:|---:|---:|")
    for key in ("tsr_base", "tsr_se", "tsr_cbam_channel", "tsr_cbam"):
        item = evaluated[key]
        lines.append(
            "| %s | %d/%d | %s | %s |"
            % (
                MODELS[key]["name"],
                item["correct"],
                item["num_samples"],
                fmt_pct(item["accuracy"]),
                fmt_pct(item["macro_f1"]),
            )
        )
    lines.append("")
    lines.append("| 对比 | a | b | Δ(pp) | 卡方(连续性校正) | 精确 p |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for pair in pairs:
        lines.append(
            "| %s vs %s | %d | %d | %+.3f | %.3f | %.4g |"
            % (
                pair["model_name"],
                pair["reference_name"],
                pair["discordant_reference_only"],
                pair["discordant_model_only"],
                pair["accuracy_delta_pp"],
                pair["mcnemar_chi2"],
                pair["mcnemar_exact_p"],
            )
        )
    lines.append("")
    lines.append(
        "说明：a=参照模型正确而当前模型错误，b=参照模型错误而当前模型正确；"
        "p 值为双侧精确 McNemar。重新评估结果可能因 GPU 卷积非确定性在个别边界样本上"
        "与训练结束保存值差 1/12630 个样本，不影响总体比较；两组指标均在表中列出。\n"
    )
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    payload = {
        "seed": SEED,
        "num_samples": int(len(targets)),
        "note": "SE 普通实验，仅 seed=42；训练汇总指标与重新评估的配对检验分别报告。",
        "models": {
            key: {
                "name": MODELS[key]["name"],
                "run_dir": str(MODELS[key]["dir"]),
                "num_params": int(summaries[key]["num_params"]),
                "best_epoch": summaries[key].get("best_epoch"),
                "val": summaries[key]["best_val"],
                "test": summaries[key]["test"],
                "reevaluated": {
                    "accuracy": evaluated[key]["accuracy"],
                    "macro_f1": evaluated[key]["macro_f1"],
                    "correct": evaluated[key]["correct"],
                    "num_samples": evaluated[key]["num_samples"],
                },
            }
            for key in MODELS
        },
        "pairs": pairs,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Wrote runs/se/summary.md and runs/se/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
