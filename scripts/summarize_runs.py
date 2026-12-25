#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 runs/ 下的对比实验结果，输出 CSV / Markdown / JSON。

用法：
    python scripts/summarize_runs.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RUN_ORDER = ("tsr_base", "tsr_ms", "tsr_cbam")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_history(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def read_report(path):
    rows = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["class_id"])] = {
                "class_name": row["class_name"],
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "support": int(row["support"]),
            }
    return rows


def read_confusions(path):
    errors = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    for row in rows[1:]:
        true_id = int(row[0].replace("true_", ""))
        for pred_header, value in zip(header[1:], row[1:]):
            pred_id = int(pred_header.replace("pred_", ""))
            count = int(value)
            if pred_id != true_id and count > 0:
                errors.append((count, true_id, pred_id))
    errors.sort(reverse=True)
    return errors


def pct(x):
    return round(100.0 * float(x), 2)


def delta_class_f1(current, baseline):
    rows = []
    for class_id in sorted(current):
        rows.append(
            (
                current[class_id]["f1"] - baseline[class_id]["f1"],
                class_id,
                current[class_id]["class_name"],
                baseline[class_id]["f1"],
                current[class_id]["f1"],
            )
        )
    rows.sort(reverse=True)
    return rows


def main():
    runs = {}
    for name in RUN_ORDER:
        run_dir = RUNS / name
        if not (run_dir / "run_summary.json").exists():
            continue
        summary = read_json(run_dir / "run_summary.json")
        metrics = read_json(run_dir / "test_metrics.json")
        report = read_report(run_dir / "test_report.csv")
        errors = read_confusions(run_dir / "test_confusion_matrix.csv")
        history = read_history(run_dir / "history.csv")
        total_train_sec = sum(float(r["epoch_time_sec"]) for r in history)
        runs[name] = {
            "run": name,
            "name": summary["model"],
            "num_params": int(summary["num_params"]),
            "best_epoch": int(summary["best_epoch"]),
            "best_val_acc": pct(summary["best_val"]["accuracy"]),
            "best_val_macro_f1": pct(summary["best_val"]["macro_f1"]),
            "test_acc": pct(metrics["accuracy"]),
            "test_macro_f1": pct(metrics["macro_f1"]),
            "test_weighted_f1": pct(metrics["weighted_f1"]),
            "test_macro_precision": pct(metrics["macro_precision"]),
            "test_macro_recall": pct(metrics["macro_recall"]),
            "test_loss": round(float(metrics["loss"]), 4),
            "val_test_gap": round(
                pct(summary["best_val"]["accuracy"]) - pct(metrics["accuracy"]), 2
            ),
            "total_train_sec": round(total_train_sec, 1),
            "epochs_trained": len(history),
            "report": report,
            "errors": errors,
        }

    baseline = runs.get("tsr_base")
    if baseline is not None:
        for name, item in runs.items():
            item["params_delta"] = item["num_params"] - baseline["num_params"]
            item["params_delta_pct"] = round(
                100.0 * item["params_delta"] / baseline["num_params"], 2
            )
            item["test_acc_delta"] = round(item["test_acc"] - baseline["test_acc"], 2)
            item["test_macro_f1_delta"] = round(
                item["test_macro_f1"] - baseline["test_macro_f1"], 2
            )

    # CSV
    csv_path = RUNS / "comparison.csv"
    csv_fields = [
        "run",
        "name",
        "num_params",
        "params_delta",
        "params_delta_pct",
        "best_epoch",
        "epochs_trained",
        "best_val_acc",
        "best_val_macro_f1",
        "test_acc",
        "test_acc_delta",
        "test_macro_f1",
        "test_macro_f1_delta",
        "test_weighted_f1",
        "test_macro_precision",
        "test_macro_recall",
        "test_loss",
        "val_test_gap",
        "total_train_sec",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for name in RUN_ORDER:
            if name in runs:
                row = {k: runs[name].get(k, "") for k in csv_fields}
                writer.writerow(row)

    # JSON for UI
    ui_runs = []
    for name in RUN_ORDER:
        if name not in runs:
            continue
        item = runs[name]
        worst = sorted(
            item["report"].values(), key=lambda r: (r["f1"], -r["support"])
        )[:5]
        ui_runs.append(
            {
                "run": name,
                "name": item["name"],
                "num_params": item["num_params"],
                "params_delta": item.get("params_delta"),
                "params_delta_pct": item.get("params_delta_pct"),
                "best_epoch": item["best_epoch"],
                "best_val_acc": item["best_val_acc"],
                "best_val_macro_f1": item["best_val_macro_f1"],
                "test_acc": item["test_acc"],
                "test_acc_delta": item.get("test_acc_delta"),
                "test_macro_f1": item["test_macro_f1"],
                "test_macro_f1_delta": item.get("test_macro_f1_delta"),
                "test_weighted_f1": item["test_weighted_f1"],
                "test_macro_precision": item["test_macro_precision"],
                "test_macro_recall": item["test_macro_recall"],
                "test_loss": item["test_loss"],
                "val_test_gap": item["val_test_gap"],
                "total_train_sec": item["total_train_sec"],
                "top_errors": [
                    {
                        "true_id": t,
                        "true_name": item["report"][t]["class_name"],
                        "pred_id": p,
                        "pred_name": item["report"][p]["class_name"],
                        "count": c,
                    }
                    for c, t, p in item["errors"][:10]
                ],
                "worst_classes": [
                    {
                        "class_id": cid,
                        "class_name": r["class_name"],
                        "precision": round(100.0 * r["precision"], 2),
                        "recall": round(100.0 * r["recall"], 2),
                        "f1": round(100.0 * r["f1"], 2),
                        "support": r["support"],
                    }
                    for cid, r in sorted(
                        item["report"].items(),
                        key=lambda kv: (kv[1]["f1"], -kv[1]["support"]),
                    )[:5]
                ],
            }
        )
    with open(RUNS / "comparison.json", "w", encoding="utf-8") as f:
        json.dump({"runs": ui_runs}, f, ensure_ascii=False, indent=2)

    # Markdown
    lines = []
    lines.append("# 交通标志识别模型对比实验结果\n")
    lines.append(
        "数据：GTSRB 官方训练子集按类别分层抽样（每类最多 200 张作为训练集，实际 7,968 张），"
        "验证集 5,328 张，测试集 12,630 张（完整官方测试集）。"
        "全部模型使用相同随机种子 42、相同数据切分与训练超参数；"
        "按验证集准确率选择最佳 checkpoint，再在测试集上评估。\n"
    )
    lines.append("| 模型 | 参数量 | 参数增量 | 最佳 epoch | 验证准确率 | 测试准确率 | 测试宏 F1 | 测试加权 F1 | 验证-测试差距 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in RUN_ORDER:
        if name not in runs:
            continue
        r = runs[name]
        lines.append(
            "| {name} | {params:,} | {delta:+,} ({deltap:.2f}%) | {epoch} | {val:.2f}% | {acc:.2f}% | {mf1:.2f}% | {wf1:.2f}% | {gap:.2f} pp |".format(
                name=r["name"],
                params=r["num_params"],
                delta=r["params_delta"],
                deltap=r["params_delta_pct"],
                epoch=r["best_epoch"],
                val=r["best_val_acc"],
                acc=r["test_acc"],
                mf1=r["test_macro_f1"],
                wf1=r["test_weighted_f1"],
                gap=r["val_test_gap"],
            )
        )
    lines.append("")
    if baseline is not None:
        lines.append("## 与基线的差异\n")
        for name in RUN_ORDER:
            if name == "tsr_base" or name not in runs:
                continue
            r = runs[name]
            lines.append(
                "- **{name}**：测试准确率 {acc:+.2f} 个百分点，测试宏 F1 {mf1:+.2f} 个百分点，"
                "参数量 {params:+,}（{deltap:+.2f}%）。".format(
                    name=r["name"],
                    acc=r["test_acc_delta"],
                    mf1=r["test_macro_f1_delta"],
                    params=r["params_delta"],
                    deltap=r["params_delta_pct"],
                )
            )
        lines.append("")
        lines.append(
            "注意：验证集准确率普遍接近 99.8%，但完整测试集准确率为 97.5%–98.3%，"
            "说明原始训练集与官方测试集之间存在域差异；应以完整测试集指标作为最终结论。\n"
        )
    for name in RUN_ORDER:
        if name not in runs:
            continue
        r = runs[name]
        lines.append("## {name}\n".format(name=r["name"]))
        lines.append("最佳验证准确率 {:.2f}%，测试准确率 {:.2f}%，测试宏 F1 {:.2f}%。\n".format(
            r["best_val_acc"], r["test_acc"], r["test_macro_f1"]))
        lines.append("测试集最难的 5 个类别（按 F1 从低到高）：\n")
        worst = sorted(r["report"].items(), key=lambda kv: (kv[1]["f1"], -kv[1]["support"]))[:5]
        lines.append("| 类别 | 精确率 | 召回率 | F1 | 样本数 |")
        lines.append("|---|---:|---:|---:|---:|")
        for cid, item in worst:
            lines.append(
                "| {} | {:.2f}% | {:.2f}% | {:.2f}% | {} |".format(
                    item["class_name"],
                    100.0 * item["precision"],
                    100.0 * item["recall"],
                    100.0 * item["f1"],
                    item["support"],
                )
            )
        lines.append("")
        if r["errors"]:
            lines.append("最主要的混淆（真实类别 → 预测类别，样本数）：\n")
            for count, true_id, pred_id in r["errors"][:5]:
                lines.append(
                    "- true_{:02d} → pred_{:02d}：{} 张".format(true_id, pred_id, count)
                )
            lines.append("")
    if baseline is not None:
        for name in ("tsr_ms", "tsr_cbam"):
            if name not in runs:
                continue
            r = runs[name]
            diff = delta_class_f1(r["report"], baseline["report"])
            lines.append("## {name} 相对基线的类别级 F1 变化\n".format(name=r["name"]))
            lines.append("提升最大的 3 个类别：\n")
            for d, cid, cname, old, new in diff[:3]:
                lines.append(
                    "- {}：{:.2f}% → {:.2f}%（{:+.2f} pp）".format(
                        cname, 100.0 * old, 100.0 * new, 100.0 * d
                    )
                )
            lines.append("\n下降最大的 3 个类别：\n")
            for d, cid, cname, old, new in diff[-3:]:
                lines.append(
                    "- {}：{:.2f}% → {:.2f}%（{:+.2f} pp）".format(
                        cname, 100.0 * old, 100.0 * new, 100.0 * d
                    )
                )
            lines.append("")
    with open(RUNS / "comparison.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Wrote runs/comparison.csv, runs/comparison.json, runs/comparison.md")
    for name in RUN_ORDER:
        if name in runs:
            r = runs[name]
            print(
                "{:12s} params={:,} test_acc={:.2f}% macroF1={:.2f}%".format(
                    r["name"], r["num_params"], r["test_acc"], r["test_macro_f1"]
                )
            )


if __name__ == "__main__":
    main()
