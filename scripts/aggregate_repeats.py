#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总多随机种子重复实验，输出每个 seed 的结果和均值±样本标准差。

目录约定：
    已有首轮：runs/tsr_base、runs/tsr_ms、runs/tsr_cbam（seed=42）
    新增重复：runs/repeats/seed_<seed>/tsr_base 等

用法：
    python scripts/aggregate_repeats.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
MODELS = (
    ("tsr_base", "TSR-BaseCNN"),
    ("tsr_ms", "TSR-MSNet"),
    ("tsr_cbam", "TSR-CBAMNet"),
)
MODEL_ORDER = {key: i for i, (key, _) in enumerate(MODELS)}


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_history(path: Path):
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def discover_run_dirs():
    """Return (seed, model_key, run_dir)."""
    found = []
    # seed 42 was run before the repeats directory was created.
    for model_key, _ in MODELS:
        run_dir = RUNS / model_key
        if (run_dir / "run_summary.json").is_file():
            found.append((42, model_key, run_dir))

    repeats = RUNS / "repeats"
    if repeats.is_dir():
        for seed_dir in sorted(repeats.glob("seed_*")):
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            for model_key, _ in MODELS:
                run_dir = seed_dir / model_key
                if (run_dir / "run_summary.json").is_file():
                    found.append((seed, model_key, run_dir))
    # De-duplicate by path, then sort.
    unique = {}
    for seed, model_key, run_dir in found:
        unique[run_dir.resolve()] = (seed, model_key, run_dir)
    items = list(unique.values())
    items.sort(key=lambda x: (MODEL_ORDER.get(x[1], 99), x[0]))
    return items


def load_run(seed, model_key, run_dir):
    summary = read_json(run_dir / "run_summary.json")
    config = summary.get("config", {})
    history = read_history(run_dir / "history.csv")
    actual_seed = int(summary.get("seed", config.get("seed", seed)))
    same_epochs = len(history)
    train_seconds = sum(float(row.get("epoch_time_sec", 0.0)) for row in history)
    return {
        "seed": actual_seed,
        "model_key": model_key,
        "model": summary.get("model", model_key),
        "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "num_params": int(summary.get("num_params", 0)),
        "best_epoch": int(summary.get("best_epoch", 0)),
        "stopped_early": bool(summary.get("stopped_early", False)),
        "epochs_trained": same_epochs,
        "train_seconds": train_seconds,
        "train_subset_per_class": int(config.get("train_subset_per_class", 0)),
        "val_acc": float(summary["best_val"]["accuracy"]),
        "val_macro_f1": float(summary["best_val"]["macro_f1"]),
        "test_acc": float(summary["test"]["accuracy"]),
        "test_macro_f1": float(summary["test"]["macro_f1"]),
        "test_weighted_f1": float(summary["test"]["weighted_f1"]),
        "test_loss": float(summary["test"]["loss"]),
    }


def mean_std(values):
    values = [float(v) for v in values]
    if not values:
        return (None, None)
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return (mean, std)


def fmt_mean_std(values, digits=3):
    mean, std = mean_std(values)
    if mean is None:
        return "-"
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (mean, std)


def fmt_tuple(values, digits=3, percent=False):
    mean, std = values
    if mean is None:
        return "-"
    scale = 100.0 if percent else 1.0
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (
        mean * scale,
        std * scale,
    )


def main():
    runs = [load_run(*item) for item in discover_run_dirs()]
    if not runs:
        print("No complete runs found.")
        return 1

    by_model = {}
    for run in runs:
        by_model.setdefault(run["model_key"], []).append(run)
    for items in by_model.values():
        items.sort(key=lambda r: r["seed"])

    # Per-run CSV.
    per_run_csv = RUNS / "repeats" / "runs.csv"
    per_run_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed",
        "model_key",
        "model",
        "run_dir",
        "num_params",
        "best_epoch",
        "epochs_trained",
        "stopped_early",
        "train_seconds",
        "train_subset_per_class",
        "val_acc",
        "val_macro_f1",
        "test_acc",
        "test_macro_f1",
        "test_weighted_f1",
        "test_loss",
    ]
    with open(per_run_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({key: run.get(key) for key in fields})

    # Aggregate by model.
    aggregates = []
    for model_key, default_name in MODELS:
        items = by_model.get(model_key, [])
        if not items:
            continue
        aggregates.append(
            {
                "model_key": model_key,
                "model": items[0]["model"] or default_name,
                "n": len(items),
                "seeds": [r["seed"] for r in items],
                "num_params": items[0]["num_params"],
                "val_acc": mean_std(r["val_acc"] for r in items),
                "val_macro_f1": mean_std(r["val_macro_f1"] for r in items),
                "test_acc": mean_std(r["test_acc"] for r in items),
                "test_macro_f1": mean_std(r["test_macro_f1"] for r in items),
                "test_weighted_f1": mean_std(r["test_weighted_f1"] for r in items),
                "best_epoch": mean_std(r["best_epoch"] for r in items),
                "test_loss": mean_std(r["test_loss"] for r in items),
            }
        )

    # Pairwise differences against the baseline, paired by seed.
    baseline_by_seed = {r["seed"]: r for r in by_model.get("tsr_base", [])}
    pairs = []
    for model_key, _ in MODELS:
        if model_key == "tsr_base":
            continue
        model_by_seed = {r["seed"]: r for r in by_model.get(model_key, [])}
        common = sorted(set(baseline_by_seed) & set(model_by_seed))
        if not common:
            continue
        acc_deltas = [
            100.0 * (model_by_seed[s]["test_acc"] - baseline_by_seed[s]["test_acc"])
            for s in common
        ]
        f1_deltas = [
            100.0
            * (model_by_seed[s]["test_macro_f1"] - baseline_by_seed[s]["test_macro_f1"])
            for s in common
        ]
        pairs.append(
            {
                "model": model_by_seed[common[0]]["model"],
                "baseline": baseline_by_seed[common[0]]["model"],
                "seeds": common,
                "acc_delta_pp": acc_deltas,
                "acc_delta_mean": mean_std(acc_deltas),
                "f1_delta_pp": f1_deltas,
                "f1_delta_mean": mean_std(f1_deltas),
                "positive_seeds": sum(1 for v in acc_deltas if v > 0),
            }
        )

    payload = {
        "note": (
            "seed 42 为首轮实验，seed 123/2024 为补跑；同一个 seed 下三个模型使用相同的"
            "训练/验证清单和同一份每类最多 200 张的训练子集（子集抽样也由 seed 控制）。"
            "std 为样本标准差；n=3 时仅作波动幅度描述，不构成强统计结论。"
        ),
        "runs": runs,
        "aggregates": aggregates,
        "pairs": pairs,
    }
    with open(RUNS / "repeats" / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Markdown report.
    lines = ["# 多随机种子重复实验汇总\n"]
    lines.append(
        "seed 42 为首轮实验，seed 123/2024 为补跑；同一个 seed 下三个模型共享同一份"
        "训练/验证清单及同一份每类最多 200 张的训练子集。验证集用于选择最佳 checkpoint，"
        "下表测试指标均为完整官方测试集（12,630 张）上的结果。\n"
    )
    lines.append("## 每个模型的均值 ± 样本标准差\n")
    lines.append(
        "| 模型 | 重复次数 | 参数量 | 验证准确率(%) | 测试准确率(%) | 测试宏 F1(%) | 测试加权 F1(%) | 最佳 epoch |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in aggregates:
        lines.append(
            "| {model} | {n} | {params:,} | {val} | {test} | {macro} | {weighted} | {epoch} |".format(
                model=item["model"],
                n=item["n"],
                params=item["num_params"],
                val=fmt_tuple(item["val_acc"], percent=True),
                test=fmt_tuple(item["test_acc"], percent=True),
                macro=fmt_tuple(item["test_macro_f1"], percent=True),
                weighted=fmt_tuple(item["test_weighted_f1"], percent=True),
                epoch=fmt_tuple(item["best_epoch"], 1),
            )
        )
    lines.append("")
    lines.append("## 逐 seed 明细\n")
    lines.append(
        "| seed | 模型 | 验证准确率(%) | 测试准确率(%) | 测试宏 F1(%) | 最佳 epoch | 实际训练 epoch | 提前停止 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
    for run in runs:
        lines.append(
            "| {seed} | {model} | {val:.3f} | {test:.3f} | {macro:.3f} | {best} | {epochs} | {early} |".format(
                seed=run["seed"],
                model=run["model"],
                val=100.0 * run["val_acc"],
                test=100.0 * run["test_acc"],
                macro=100.0 * run["test_macro_f1"],
                best=run["best_epoch"],
                epochs=run["epochs_trained"],
                early="是" if run["stopped_early"] else "否",
            )
        )
    lines.append("")
    lines.append("## 相对基线的配对差异\n")
    lines.append(
        "同一 seed 的模型与基线使用同一份训练子集和同一份测试集；差值单位为百分点（pp）。"
    )
    if pairs:
        lines.append("")
        lines.append("| 对比 | seed | 准确率差(pp) | 宏 F1 差(pp) | 准确率差均值±标准差(pp) | 宏 F1 差均值±标准差(pp) | 准确率为正的 seed 数 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for pair in pairs:
            for i, seed in enumerate(pair["seeds"]):
                lines.append(
                    "| {model} vs {base} | {seed} | {acc:+.3f} | {f1:+.3f} | {acc_ms} | {f1_ms} | {pos}/{n} |".format(
                        model=pair["model"],
                        base=pair["baseline"],
                        seed=seed,
                        acc=pair["acc_delta_pp"][i],
                        f1=pair["f1_delta_pp"][i],
                        acc_ms=fmt_mean_std(pair["acc_delta_pp"]),
                        f1_ms=fmt_mean_std(pair["f1_delta_pp"]),
                        pos=pair["positive_seeds"],
                        n=len(pair["seeds"]),
                    )
                )
    else:
        lines.append("\n未找到可配对的基线/模型 seed。")
    lines.append("")
    lines.append(
        "说明：n=3 时样本标准差波动很大；上述结果仍需结合逐 seed 方向和类别级指标，"
        "不能把 0.0x pp 的均值差当成稳定结构优势。\n"
    )

    md_path = RUNS / "repeats" / "summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Wrote %s" % per_run_csv)
    print("Wrote %s" % (RUNS / "repeats" / "summary.json"))
    print("Wrote %s" % md_path)
    for item in aggregates:
        print(
            "%s: n=%d test_acc=%.3f±%.3f test_macro_f1=%.3f±%.3f"
            % (
                item["model"],
                item["n"],
                100.0 * item["test_acc"][0],
                100.0 * item["test_acc"][1],
                100.0 * item["test_macro_f1"][0],
                100.0 * item["test_macro_f1"][1],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
