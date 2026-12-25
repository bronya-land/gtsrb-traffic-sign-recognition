#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SE-Net 多随机种子复验：seed=42/123/2024 与同 seed 基线比较。

seed=42 使用首轮结果（runs/tsr_base 与 runs/se/seed_42/tsr_se）；
seed=123/2024 使用补跑结果（runs/repeats/seed_<seed>/...）。
所有运行共享同一份验证集、测试集（12,630 张）和训练配置；同一个 seed 下
Base 与 SE 使用相同的每类 200 张训练子集、初始化与数据顺序。

脚本同时读取训练结束保存的指标，并重新评估 checkpoint 做逐 seed 的
配对 McNemar 精确检验；两者可能因 GPU 卷积非确定性在个别边界样本上相差 1 张。

用法：
    python scripts/compare_se_repeats.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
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

SEEDS = (42, 123, 2024)
MODELS = {
    "tsr_base": "TSR-BaseCNN",
    "tsr_se": "TSR-SENet",
}


def run_dir(seed: int, model_key: str) -> Path:
    if model_key == "tsr_base":
        if seed == 42:
            return ROOT / "runs" / "tsr_base"
        return ROOT / "runs" / "repeats" / ("seed_%d" % seed) / "tsr_base"
    if model_key == "tsr_se":
        if seed == 42:
            return ROOT / "runs" / "se" / "seed_42" / "tsr_se"
        return ROOT / "runs" / "repeats" / ("seed_%d" % seed) / "tsr_se"
    raise KeyError(model_key)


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


def load_summary(seed: int, model_key: str) -> dict:
    path = run_dir(seed, model_key) / "run_summary.json"
    if not path.is_file():
        raise SystemExit("找不到训练汇总：%s" % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_checkpoint(seed: int, model_key: str, device: torch.device) -> dict:
    run = run_dir(seed, model_key)
    path = run / "best.pt"
    if not path.is_file():
        raise SystemExit("找不到 checkpoint：%s" % path)

    model, checkpoint = load_checkpoint(path, device="cpu")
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
    result = evaluate_loader(
        model,
        loader,
        nn.CrossEntropyLoss(),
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
    }


def mean_std(values) -> tuple[float | None, float | None]:
    values = [float(v) for v in values]
    if not values:
        return (None, None)
    return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt_mean_std(values, digits: int = 3) -> str:
    mean, std = mean_std(values)
    if mean is None:
        return "-"
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (mean, std)


def fmt_pairs(pair, digits: int = 3, percent: bool = False) -> str:
    mean, std = pair
    if mean is None:
        return "-"
    scale = 100.0 if percent else 1.0
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (mean * scale, std * scale)


def pct(value: float) -> str:
    return "%.3f%%" % (100.0 * value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    missing = [s for s in seeds if s not in SEEDS]
    if missing:
        raise SystemExit("只支持 seeds=%s，收到 %s" % (list(SEEDS), missing))

    device = resolve_device(args.device)
    set_seed(0, deterministic=False)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    per_seed = {}
    first_targets = None
    for seed in seeds:
        per_seed[seed] = {}
        for key in MODELS:
            summary = load_summary(seed, key)
            result = evaluate_checkpoint(seed, key, device)
            if first_targets is None:
                first_targets = result["y"]
            elif not (first_targets == result["y"]).all():
                raise RuntimeError("不同 checkpoint 的测试集顺序不一致：seed=%d %s" % (seed, key))
            per_seed[seed][key] = {"summary": summary, "evaluated": result}
            print(
                "seed=%d %-10s acc=%.4f%% correct=%d/%d"
                % (
                    seed,
                    key,
                    result["accuracy"] * 100.0,
                    result["correct"],
                    result["num_samples"],
                )
            )

    out_dir = ROOT / "runs" / "se" / "repeats"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for key in MODELS:
            result = per_seed[seed][key]["evaluated"]
            with open(pred_dir / ("seed_%d_%s.csv" % (seed, key)), "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_index", "true", "pred"])
                for i, (t, p) in enumerate(zip(result["y"].tolist(), result["pred"].tolist())):
                    writer.writerow([i, t, p])

    # Per-run and aggregate data.
    runs = []
    for seed in seeds:
        for key in MODELS:
            summary = per_seed[seed][key]["summary"]
            ev = per_seed[seed][key]["evaluated"]
            runs.append(
                {
                    "seed": seed,
                    "model_key": key,
                    "model": MODELS[key],
                    "run_dir": str(run_dir(seed, key)),
                    "num_params": int(summary["num_params"]),
                    "best_epoch": summary.get("best_epoch"),
                    "val_acc": float(summary["best_val"]["accuracy"]),
                    "test_acc": float(summary["test"]["accuracy"]),
                    "test_macro_f1": float(summary["test"]["macro_f1"]),
                    "test_weighted_f1": float(summary["test"]["weighted_f1"]),
                    "reeval_acc": ev["accuracy"],
                    "reeval_macro_f1": ev["macro_f1"],
                    "reeval_correct": ev["correct"],
                }
            )

    aggregates = []
    for key in MODELS:
        items = [r for r in runs if r["model_key"] == key]
        aggregates.append(
            {
                "model_key": key,
                "model": MODELS[key],
                "n": len(items),
                "seeds": [r["seed"] for r in items],
                "num_params": items[0]["num_params"] if items else 0,
                "val_acc": list(mean_std(r["val_acc"] for r in items)),
                "test_acc": list(mean_std(r["test_acc"] for r in items)),
                "test_macro_f1": list(mean_std(r["test_macro_f1"] for r in items)),
                "test_weighted_f1": list(mean_std(r["test_weighted_f1"] for r in items)),
                "reeval_acc": list(mean_std(r["reeval_acc"] for r in items)),
                "reeval_macro_f1": list(mean_std(r["reeval_macro_f1"] for r in items)),
                "best_epoch": list(mean_std(r["best_epoch"] for r in items)),
            }
        )

    pairs = []
    for seed in seeds:
        ref_ev = per_seed[seed]["tsr_base"]["evaluated"]
        model_ev = per_seed[seed]["tsr_se"]["evaluated"]
        ref_ok = ref_ev["pred"] == ref_ev["y"]
        model_ok = model_ev["pred"] == model_ev["y"]
        a = int((ref_ok & ~model_ok).sum())
        b = int((~ref_ok & model_ok).sum())
        pairs.append(
            {
                "seed": seed,
                "model": "tsr_se",
                "reference": "tsr_base",
                "model_name": MODELS["tsr_se"],
                "reference_name": MODELS["tsr_base"],
                "reference_correct": ref_ev["correct"],
                "model_correct": model_ev["correct"],
                "discordant_reference_only": a,
                "discordant_model_only": b,
                "accuracy_delta_pp": 100.0 * (model_ev["accuracy"] - ref_ev["accuracy"]),
                "mcnemar_chi2": mcnemar_chi2(a, b),
                "mcnemar_exact_p": mcnemar_exact(a, b),
            }
        )

    delta_values = [p["accuracy_delta_pp"] for p in pairs]
    test_delta_values = []
    for seed in seeds:
        base_s = per_seed[seed]["tsr_base"]["summary"]["test"]["accuracy"]
        se_s = per_seed[seed]["tsr_se"]["summary"]["test"]["accuracy"]
        test_delta_values.append(100.0 * (se_s - base_s))

    payload = {
        "seeds": list(seeds),
        "num_samples": int(len(first_targets)),
        "note": (
            "SE 多随机种子复验；seed=42 为首轮，seed=123/2024 为补跑。"
            "同一 seed 下 Base 与 SE 共享训练/验证清单、每类最多 200 张训练子集、"
            "初始化、数据顺序与增强随机性。主表使用训练保存值，配对 McNemar 使用统一重评估值；"
            "GPU 卷积非确定性可能造成个别边界样本差异。"
        ),
        "runs": runs,
        "aggregates": aggregates,
        "pairs": pairs,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    fields = [
        "seed",
        "model_key",
        "model",
        "run_dir",
        "num_params",
        "best_epoch",
        "val_acc",
        "test_acc",
        "test_macro_f1",
        "test_weighted_f1",
        "reeval_acc",
        "reeval_macro_f1",
        "reeval_correct",
    ]
    with open(out_dir / "runs.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow(run)

    lines = ["# SE-Net 多随机种子复验（seed=42/123/2024）\n"]
    lines.append(
        "seed=42 为首轮实验，seed=123 与 seed=2024 为补跑。同一 seed 下 Base 与 SE "
        "共享训练/验证清单、每类最多 200 张的训练子集、初始化、数据顺序与增强随机性；"
        "验证集用于选择最佳 checkpoint，测试集为完整官方测试集（12,630 张）。\n"
    )
    lines.append("## 1. 逐 seed 主结果（训练保存值）\n")
    lines.append("| Seed | 模型 | 参数量 | Best epoch | Val Acc | Test Acc | Macro F1 | ΔTest Acc vs Base |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        base_acc = next(
            r["test_acc"] for r in runs if r["seed"] == run["seed"] and r["model_key"] == "tsr_base"
        )
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s | %+.3f |"
            % (
                run["seed"],
                run["model"],
                format(run["num_params"], ","),
                run["best_epoch"],
                pct(run["val_acc"]),
                pct(run["test_acc"]),
                pct(run["test_macro_f1"]),
                100.0 * (run["test_acc"] - base_acc),
            )
        )
    lines.append("")
    lines.append("## 2. 均值 ± 样本标准差（n=3）\n")
    lines.append("| 模型 | 参数量 | Val Acc | Test Acc | Macro F1 | Test Weighted F1 | Best epoch |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for item in aggregates:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (
                item["model"],
                format(item["num_params"], ","),
                fmt_pairs(item["val_acc"], percent=True),
                fmt_pairs(item["test_acc"], percent=True),
                fmt_pairs(item["test_macro_f1"], percent=True),
                fmt_pairs(item["test_weighted_f1"], percent=True),
                fmt_pairs(item["best_epoch"], 1),
            )
        )
    lines.append("")
    lines.append("## 3. 同 seed 配对 McNemar 检验（统一重评估）\n")
    lines.append("| Seed | Base 正确 | SE 正确 | a | b | Δ(pp) | 卡方(校正) | 精确 p |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pair in pairs:
        lines.append(
            "| %d | %d/%d | %d/%d | %d | %d | %+.3f | %.3f | %.4g |"
            % (
                pair["seed"],
                pair["reference_correct"],
                payload["num_samples"],
                pair["model_correct"],
                payload["num_samples"],
                pair["discordant_reference_only"],
                pair["discordant_model_only"],
                pair["accuracy_delta_pp"],
                pair["mcnemar_chi2"],
                pair["mcnemar_exact_p"],
            )
        )
    lines.append("")
    lines.append(
        "相对基线的训练保存值测试准确率差："
        + "，".join("seed=%d %+0.3fpp" % (s, d) for s, d in zip(seeds, test_delta_values))
        + "；均值 %s pp，%d/%d 个 seed 为正。"
        % (fmt_mean_std(test_delta_values), sum(1 for v in test_delta_values if v > 0), len(seeds))
    )
    lines.append(
        "配对重评估准确率差："
        + "，".join("seed=%d %+0.3fpp" % (p["seed"], p["accuracy_delta_pp"]) for p in pairs)
        + "；均值 %s pp。"
        % fmt_mean_std(delta_values)
    )
    lines.append("")
    lines.append(
        "说明：a=参照模型正确而 SE 错误，b=参照模型错误而 SE 正确；p 值为双侧精确 McNemar。"
        "逐 seed 的检验相互不独立（同一测试集、不同模型），因此不做跨 seed 的 p 值合并。"
        "n=3 时样本标准差波动很大，均值与符号一致性只作复验证据，不构成强普遍结论。\n"
    )
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Wrote runs/se/repeats/summary.md, summary.json, runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
