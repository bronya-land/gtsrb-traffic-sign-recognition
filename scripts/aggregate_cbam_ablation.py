#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 CBAM 组件/位置消融实验（指定 seed，测试集固定 12,630 张）。

变体：
    Base                     无注意力
    CBAM-ChannelNet          仅通道注意力，四个 stage
    CBAM-SpatialNet          仅空间注意力，四个 stage
    CBAMNet                  完整 CBAM，四个 stage（主模型）
    CBAM-Stage34Net          完整 CBAM，仅 stage3/4
    CBAM-Stage4Net           完整 CBAM，仅 stage4

用法：
    python scripts/aggregate_cbam_ablation.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEFAULT_SEEDS = (42, 123, 2024)
VARIANTS = (
    ("tsr_base", "TSR-BaseCNN"),
    ("tsr_cbam_channel", "TSR-CBAM-ChannelNet"),
    ("tsr_cbam_spatial", "TSR-CBAM-SpatialNet"),
    ("tsr_cbam", "TSR-CBAMNet"),
    ("tsr_cbam_stage34", "TSR-CBAM-Stage34Net"),
    ("tsr_cbam_stage4", "TSR-CBAM-Stage4Net"),
)
MODEL_ORDER = {key: i for i, (key, _) in enumerate(VARIANTS)}
ABLATION_KEYS = (
    "tsr_cbam_channel",
    "tsr_cbam_spatial",
    "tsr_cbam_stage34",
    "tsr_cbam_stage4",
)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_history(path: Path):
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_dir_for(key: str, seed: int) -> Path:
    if key in ("tsr_base", "tsr_ms", "tsr_cbam"):
        if seed == 42:
            return RUNS / key
        return RUNS / "repeats" / ("seed_%d" % seed) / key
    return RUNS / "ablation" / ("seed_%d" % seed) / key


def discover_runs(seeds):
    found = []
    for key, _ in VARIANTS:
        for seed in seeds:
            run_dir = run_dir_for(key, seed)
            if (run_dir / "run_summary.json").is_file():
                found.append((seed, key, run_dir))
    found.sort(key=lambda item: (MODEL_ORDER[item[1]], item[0]))
    return found


def load_run(seed, key, run_dir):
    summary = read_json(run_dir / "run_summary.json")
    config = summary.get("config", {})
    history = read_history(run_dir / "history.csv")
    return {
        "seed": int(summary.get("seed", config.get("seed", seed))),
        "model_key": key,
        "model": summary.get("model", key),
        "run_dir": str(run_dir.relative_to(ROOT)).replace("\\", "/"),
        "num_params": int(summary.get("num_params", 0)),
        "best_epoch": int(summary.get("best_epoch", 0)),
        "stopped_early": bool(summary.get("stopped_early", False)),
        "epochs_trained": len(history),
        "train_seconds": sum(float(row.get("epoch_time_sec", 0.0)) for row in history),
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


def fmt_mean_std_pair(pair, digits=3, scale=100.0):
    mean, std = pair
    if mean is None:
        return "-"
    return ("%." + str(digits) + "f ± %." + str(digits) + "f") % (
        mean * scale,
        std * scale,
    )


def deltas_against(variant_seed, reference_seed, metric):
    common = sorted(set(variant_seed) & set(reference_seed))
    values = [100.0 * (variant_seed[s][metric] - reference_seed[s][metric]) for s in common]
    return common, values


def fmt_delta(values):
    return " ".join("%+.3f" % value for value in values)


def fmt_delta_pair(pair):
    mean, std = pair
    if mean is None:
        return "-"
    return "%+.3f ± %.3f" % (mean, std)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="只汇总指定 seed，例如 --seeds 42",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = tuple(args.seeds)
    runs = [load_run(*item) for item in discover_runs(seeds)]
    if not runs:
        print("No complete ablation runs found.")
        return 1

    by_key = {}
    by_key_seed = {}
    for run in runs:
        by_key.setdefault(run["model_key"], []).append(run)
        by_key_seed.setdefault(run["model_key"], {})[run["seed"]] = run
    for items in by_key.values():
        items.sort(key=lambda r: r["seed"])

    aggregates = []
    for key, default_name in VARIANTS:
        items = by_key.get(key, [])
        if not items:
            continue
        aggregates.append(
            {
                "model_key": key,
                "model": items[0]["model"] or default_name,
                "n": len(items),
                "seeds": [r["seed"] for r in items],
                "num_params": items[0]["num_params"],
                "val_acc": mean_std(r["val_acc"] for r in items),
                "test_acc": mean_std(r["test_acc"] for r in items),
                "test_macro_f1": mean_std(r["test_macro_f1"] for r in items),
                "test_weighted_f1": mean_std(r["test_weighted_f1"] for r in items),
                "test_loss": mean_std(r["test_loss"] for r in items),
                "best_epoch": mean_std(r["best_epoch"] for r in items),
                "train_seconds": mean_std(r["train_seconds"] for r in items),
            }
        )

    pairs_vs_base = []
    base_by_seed = by_key_seed.get("tsr_base", {})
    for key, _ in VARIANTS:
        if key == "tsr_base":
            continue
        common, acc_deltas = deltas_against(by_key_seed.get(key, {}), base_by_seed, "test_acc")
        if not common:
            continue
        _, f1_deltas = deltas_against(by_key_seed.get(key, {}), base_by_seed, "test_macro_f1")
        pairs_vs_base.append(
            {
                "model_key": key,
                "model": by_key_seed[key][common[0]]["model"],
                "baseline": "TSR-BaseCNN",
                "seeds": common,
                "acc_delta_pp": acc_deltas,
                "acc_delta_mean": mean_std(acc_deltas),
                "f1_delta_pp": f1_deltas,
                "f1_delta_mean": mean_std(f1_deltas),
                "positive_seeds": sum(1 for value in acc_deltas if value > 0),
            }
        )

    pairs_vs_full = []
    full_by_seed = by_key_seed.get("tsr_cbam", {})
    for key in ABLATION_KEYS:
        common, acc_deltas = deltas_against(by_key_seed.get(key, {}), full_by_seed, "test_acc")
        if not common:
            continue
        _, f1_deltas = deltas_against(by_key_seed.get(key, {}), full_by_seed, "test_macro_f1")
        pairs_vs_full.append(
            {
                "model_key": key,
                "model": by_key_seed[key][common[0]]["model"],
                "reference": "TSR-CBAMNet",
                "seeds": common,
                "acc_delta_pp": acc_deltas,
                "acc_delta_mean": mean_std(acc_deltas),
                "f1_delta_pp": f1_deltas,
                "f1_delta_mean": mean_std(f1_deltas),
                "positive_seeds": sum(1 for value in acc_deltas if value > 0),
            }
        )

    out_dir = RUNS / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每条 run 一行，方便后续画图/统计。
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
        "test_acc",
        "test_macro_f1",
        "test_weighted_f1",
        "test_loss",
    ]
    with open(out_dir / "runs.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({key: run.get(key) for key in fields})

    seed_text = "、".join(str(s) for s in seeds)
    counts = [item["n"] for item in aggregates]
    if min(counts) == max(counts):
        n_desc = "每个变体 n=%d" % counts[0]
    else:
        n_desc = "每个变体 n=%d–%d" % (min(counts), max(counts))
    if len(seeds) == 1:
        scope_note = (
            "本汇总仅包含 seed=%s，%s；单 seed 结果仅作初步比较，"
            "不估计随机种子导致的方差。" % (seed_text, n_desc)
        )
    else:
        scope_note = (
            "本汇总包含 seed=%s，%s；标准差（样本标准差）仅作波动描述。"
            % (seed_text, n_desc)
        )
    payload = {
        "note": (
            "CBAM 组件/位置消融。%s"
            "同一 seed 下训练/验证清单一致；测试集固定为官方完整 12,630 张。"
            "验证集用于选 best checkpoint；seed 42 的 Base/完整 CBAM 来自首轮，"
            "其他 seed 来自 repeats；新增消融变体位于 runs/ablation/seed_<seed>/<model>。"
            % scope_note
        ),
        "runs": runs,
        "aggregates": aggregates,
        "pairs_vs_base": pairs_vs_base,
        "pairs_vs_full_cbam": pairs_vs_full,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# CBAM 消融实验汇总\n"]
    lines.append(
        scope_note + "同一 seed 下共享训练/验证清单与每类最多 200 张训练子集；"
        "验证集选 best checkpoint，最终指标在完整测试集（12,630 张）上计算。\n"
    )
    lines.append("## 1. 主结果\n")
    lines.append(
        "| 模型 | n | 参数量 | 验证准确率(%) | 测试准确率(%) | 宏 F1(%) | 加权 F1(%) | 最佳 epoch | 平均训练时间(s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in aggregates:
        lines.append(
            "| {model} | {n} | {params:,} | {val} | {test} | {macro} | {weighted} | {epoch} | {seconds} |".format(
                model=item["model"],
                n=item["n"],
                params=item["num_params"],
                val=fmt_mean_std_pair(item["val_acc"]),
                test=fmt_mean_std_pair(item["test_acc"]),
                macro=fmt_mean_std_pair(item["test_macro_f1"]),
                weighted=fmt_mean_std_pair(item["test_weighted_f1"]),
                epoch=fmt_mean_std_pair(item["best_epoch"], 1, 1.0),
                seconds=fmt_mean_std_pair(item["train_seconds"], 1, 1.0),
            )
        )
    lines.append("")

    lines.append("## 2. 逐 seed 测试准确率(%)\n")
    header = "| seed | " + " | ".join(name for _, name in VARIANTS) + " |"
    lines.append(header)
    lines.append("|---:|" + "---:|" * len(VARIANTS))
    for seed in seeds:
        cells = []
        for key, _ in VARIANTS:
            run = by_key_seed.get(key, {}).get(seed)
            cells.append("%.3f" % (100.0 * run["test_acc"]) if run else "-")
        lines.append("| %d | %s |" % (seed, " | ".join(cells)))
    lines.append("")

    lines.append("## 3. 相对基线(TSR-BaseCNN)的配对测试准确率差\n")
    lines.append("| 模型 | 有效 seed | 逐 seed Δ(pp) | 平均 Δ(pp) | 宏 F1 平均 Δ(pp) | 优于基线 seed 数 |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for pair in pairs_vs_base:
        lines.append(
            "| {model} | {seeds} | {deltas} | {mean} | {f1} | {pos}/{n} |".format(
                model=pair["model"],
                seeds=",".join(str(s) for s in pair["seeds"]),
                deltas=fmt_delta(pair["acc_delta_pp"]),
                mean=fmt_delta_pair(pair["acc_delta_mean"]),
                f1=fmt_delta_pair(pair["f1_delta_mean"]),
                pos=pair["positive_seeds"],
                n=len(pair["seeds"]),
            )
        )
    lines.append("")

    lines.append("## 4. 组件/位置消融相对完整 CBAMNet 的配对测试准确率差\n")
    lines.append("| 变体 | 有效 seed | 逐 seed Δ(pp) | 平均 Δ(pp) | 宏 F1 平均 Δ(pp) | 优于完整 CBAM 的 seed 数 |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for pair in pairs_vs_full:
        lines.append(
            "| {model} | {seeds} | {deltas} | {mean} | {f1} | {pos}/{n} |".format(
                model=pair["model"],
                seeds=",".join(str(s) for s in pair["seeds"]),
                deltas=fmt_delta(pair["acc_delta_pp"]),
                mean=fmt_delta_pair(pair["acc_delta_mean"]),
                f1=fmt_delta_pair(pair["f1_delta_mean"]),
                pos=pair["positive_seeds"],
                n=len(pair["seeds"]),
            )
        )
    lines.append("")
    lines.append(
        "解读时应结合组件与位置两个角度：通道/空间分支各自的作用，以及把 CBAM "
        "放在浅层是否过约束。若完整 CBAM 仍低于基线，不能只凭消融中某一条更高就"
        "宣称整体改进；应同时报告相对基线的差和 seed 波动。\n"
    )
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Found %d runs, %d variants" % (len(runs), len(aggregates)))
    for item in aggregates:
        print(
            "%-22s n=%d test=%s macroF1=%s params=%s"
            % (
                item["model"],
                item["n"],
                fmt_mean_std_pair(item["test_acc"]),
                fmt_mean_std_pair(item["test_macro_f1"]),
                format(item["num_params"], ","),
            )
        )
    print("Wrote runs/ablation/summary.md, summary.json, runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
