#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对完整测试集上的成对预测做 McNemar 显著性检验。

用法：
    python scripts/paired_significance.py

输出：
    runs/significance.md
    runs/significance.json
    runs/predictions_<run>.csv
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
RUN_ORDER = ("tsr_base", "tsr_ms", "tsr_cbam")


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value; a,b are discordant counts."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(a, b) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar_chi2(a, b):
    n = a + b
    if n == 0:
        return 0.0
    return (abs(a - b) - 1.0) ** 2 / n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(0, deterministic=False)
    criterion = nn.CrossEntropyLoss()
    predictions = {}
    targets = None
    metrics = {}

    for run in RUN_ORDER:
        checkpoint_path = ROOT / "runs" / run / "best.pt"
        if not checkpoint_path.is_file():
            print("Skip %s: no checkpoint" % run)
            continue
        model, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
        model = model.to(device)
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
        pred = result["logits"].argmax(axis=1).astype("int64")
        y = result["targets"].astype("int64")
        if targets is None:
            targets = y
        elif not (targets == y).all():
            raise RuntimeError("Test manifest order differs for %s" % run)
        predictions[run] = pred
        metrics[run] = {
            "accuracy": float(result["accuracy"]),
            "macro_f1": float(result["macro_f1"]),
            "correct": int((pred == y).sum()),
            "num_samples": int(len(y)),
        }
        out_csv = ROOT / "runs" / ("predictions_%s.csv" % run)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_index", "true", "pred"])
            for i, (t, p) in enumerate(zip(y.tolist(), pred.tolist())):
                writer.writerow([i, t, p])
        print(
            "%s: acc=%.4f%% correct=%d/%d"
            % (run, 100.0 * result["accuracy"], metrics[run]["correct"], len(y))
        )

    if targets is None:
        print("No predictions; nothing to do.")
        return 1

    pairs = []
    base_run = "tsr_base"
    if base_run in predictions:
        for run in RUN_ORDER:
            if run == base_run or run not in predictions:
                continue
            base_ok = predictions[base_run] == targets
            run_ok = predictions[run] == targets
            base_only = int((base_ok & ~run_ok).sum())
            run_only = int((~base_ok & run_ok).sum())
            pairs.append(
                {
                    "baseline": base_run,
                    "model": run,
                    "base_correct": int(base_ok.sum()),
                    "model_correct": int(run_ok.sum()),
                    "discordant_base_only": base_only,
                    "discordant_model_only": run_only,
                    "accuracy_delta_pp": 100.0
                    * (metrics[run]["accuracy"] - metrics[base_run]["accuracy"]),
                    "mcnemar_chi2": mcnemar_chi2(base_only, run_only),
                    "mcnemar_exact_p": mcnemar_exact(base_only, run_only),
                }
            )

    payload = {
        "num_samples": int(len(targets)),
        "positive_class": "correct prediction",
        "note": "对同一测试集上的成对预测做双侧 McNemar 检验；a=基线正确而模型错误，b=基线错误而模型正确。",
        "metrics": metrics,
        "pairs": pairs,
    }
    with open(ROOT / "runs" / "significance.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = ["# 成对显著性检验（McNemar）\n"]
    lines.append(
        "测试集共 {} 张，三个模型使用同一份测试清单与顺序。"
        "双侧精确 McNemar 检验比较的是同一张图片上的“是否分类正确”。\n".format(
            len(targets)
        )
    )
    lines.append("| 模型 | 正确数/总数 | 测试准确率 | 相对基线准确率变化 |")
    lines.append("|---|---:|---:|---:|")
    for run in RUN_ORDER:
        if run not in metrics:
            continue
        lines.append(
            "| {} | {}/{} | {:.2f}% | {:.2f} pp |".format(
                run,
                metrics[run]["correct"],
                metrics[run]["num_samples"],
                100.0 * metrics[run]["accuracy"],
                100.0 * (metrics[run]["accuracy"] - metrics[base_run]["accuracy"])
                if base_run in metrics
                else 0.0,
            )
        )
    lines.append("")
    if pairs:
        lines.append("| 对比 | 基线独占正确 a | 模型独占正确 b | 准确率差 | 卡方（连续性校正） | 精确 p 值 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for pair in pairs:
            lines.append(
                "| {model} vs {base} | {a} | {b} | {delta:+.2f} pp | {chi2:.3f} | {p:.4g} |".format(
                    model=pair["model"],
                    base=pair["baseline"],
                    a=pair["discordant_base_only"],
                    b=pair["discordant_model_only"],
                    delta=pair["accuracy_delta_pp"],
                    chi2=pair["mcnemar_chi2"],
                    p=pair["mcnemar_exact_p"],
                )
            )
        lines.append("")
        lines.append(
            "解读：p 值小于 0.05 可拒绝“两模型在该测试集上错误率相同”的原假设。"
            "p 值较大时，不能把小幅度准确率差异当作确定性的结构优势。\n"
        )
    with open(ROOT / "runs" / "significance.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote runs/significance.md / runs/significance.json")
    for pair in pairs:
        print(
            "%s vs %s: a=%d b=%d delta=%+.2fpp p=%.4g"
            % (
                pair["model"],
                pair["baseline"],
                pair["discordant_base_only"],
                pair["discordant_model_only"],
                pair["accuracy_delta_pp"],
                pair["mcnemar_exact_p"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
