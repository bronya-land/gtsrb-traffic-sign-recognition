# SE-Net 对照实验协议

## 1. 实验问题

在相同 GTSRB 数据划分、相同 backbone、相同训练配置下，标准 SE（Squeeze-and-Excitation）通道注意力是否比基线取得准确率增益？同时与现有 CBAM 通道分支、完整 CBAM 比较，判断增益或损失是否来自注意力机制本身。

## 2. 模型定义

- 规范名称：`TSR-SENet`，代码类：`TSRSENet`，训练参数名：`tsr_se`。
- 在 `TSRBackbone` 的 stage1、stage2、stage3、stage4 末尾各加入一个 SE 模块。
- SE 使用全局平均池化得到通道描述符，经 `FC(C→C/r) → ReLU → FC(C/r→C) → Sigmoid`，对通道逐元素加权。
- 缩减比例 `r=16`；两个 FC 不使用偏置，与项目内 CBAM 通道分支保持相同参数预算（仅用于隔离注意力形式差异）。
- 参数量：1,260,939（43 类）；与 `TSR-CBAM-ChannelNet` 相同，但 SE 只使用平均池化描述符。

## 3. 控制变量

与主实验和 CBAM 消融实验保持一致：

- 训练集：每类最多 200 张，实际 7,968 张；验证集 5,328 张；测试集 12,630 张。
- 输入 64×64；30 epoch；batch size 128；AdamW，lr=1e-3，weight decay=1e-4；cosine 学习率；label smoothing=0.1；dropout=0.3。
- 按验证集 accuracy 选择 best checkpoint；首轮 seed=42，复验 seed=42/123/2024；GPU 混合精度训练。
- 测试阶段使用同一 `data/gtsrb/test.csv` 和同一预处理。

## 4. 运行命令

```powershell
.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 42 `
  --save-confusion-png --output-dir runs\se\seed_42\tsr_se

.\.venv\Scripts\python.exe scripts\compare_se.py

# 多 seed 复验
.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 123 `
  --save-confusion-png --output-dir runs\repeats\seed_123\tsr_se
.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 2024 `
  --save-confusion-png --output-dir runs\repeats\seed_2024\tsr_se
.\.venv\Scripts\python.exe scripts\compare_se_repeats.py
```

## 5. 比较与统计

`scripts/compare_se.py` 读取以下 best checkpoint，在完整测试集上重新评估，并做逐样本配对 McNemar 检验：

- `runs/tsr_base/best.pt`：TSR-BaseCNN
- `runs/se/seed_42/tsr_se/best.pt`：TSR-SENet
- `runs/ablation/seed_42/tsr_cbam_channel/best.pt`：TSR-CBAM-ChannelNet
- `runs/tsr_cbam/best.pt`：TSR-CBAMNet

主比较为 SE vs Base；辅助比较为 SE vs CBAM-Channel 和 SE vs CBAM。报告 accuracy、macro F1、参数量、a/b 不一致样本数和双侧精确 McNemar p 值。

## 6. 结果文件

- `runs/se/summary.md`
- `runs/se/summary.json`
- `runs/se/predictions/seed_42_*.csv`
- 训练输出：`runs/se/seed_42/tsr_se/`（`best.pt`、`history.csv`、`run_summary.json`、`test_metrics.json`、`test_report.csv`、`test_confusion_matrix.csv` 等）

## 7. 首轮结果摘要（seed=42）

> 本节只报告首轮 seed=42。多 seed 复验的结论见第 8 节；报告最终结论应以第 8 节为准。

| 模型 | 参数量 | Val Acc | Test Acc | Test Macro F1 | ΔTest Acc vs Base |
|---|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 1,250,059 | 99.794% | 98.147% | 97.519% | — |
| TSR-SENet | 1,260,939 | 99.850% | 98.448% | 97.985% | +0.301 pp |
| TSR-CBAM-ChannelNet | 1,260,939 | 99.775% | 97.482% | 96.392% | -0.665 pp |
| TSR-CBAMNet | 1,261,331 | 99.831% | 97.482% | 96.400% | -0.665 pp |

配对 McNemar（统一重评估）：SE vs Base a=76、b=113、Δ=+0.293pp、精确 p=0.008653；SE vs CBAM-Channel a=72、b=194、Δ=+0.966pp、p=4.19e-14；SE vs CBAM a=65、b=187、Δ=+0.966pp、p=7.26e-15。

结论：单 seed 下标准 SE 对基线有小幅但统计显著的增益（准确率 +0.3pp 左右，宏 F1 +0.465pp），且明显优于当前实现中的 CBAM 通道分支和完整 CBAM。由于仅有 seed=42，仍需多 seed 复验；本实验不能推广为 SE 在所有设置下都优于基线。

完整结果见 `runs/se/summary.md` 和 `README.md` 第 11 节。

## 8. 多 seed 复验（seed=42/123/2024）

按同一协议补跑 seed=123 与 seed=2024，并在三个 seed 上重新评估 Base/SE 的 best checkpoint。逐 seed 结果：

| Seed | Base Test Acc | SE Test Acc | Base Macro F1 | SE Macro F1 | ΔAcc (pp) | McNemar 精确 p |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 98.147% | 98.448% | 97.519% | 97.985% | +0.301 | 0.008653 |
| 123 | 98.234% | 98.409% | 97.779% | 97.975% | +0.174 | 0.1519 |
| 2024 | 98.377% | 98.084% | 98.041% | 97.135% | -0.293 | 0.01766 |

均值 ± 标准差（n=3）：Base Test Acc 98.253 ± 0.116%、Macro F1 97.780 ± 0.261%；SE Test Acc 98.314 ± 0.200%、Macro F1 97.698 ± 0.487%。准确率差均值 +0.061 ± 0.313 pp（2/3 seed 为正）；统一重评估差均值 +0.055 ± 0.308 pp。逐 seed p 值不合并。

结论：复验未支持“SE 稳定优于基线”。seed=42 的 +0.301pp 是单次有利结果；seed=2024 上 SE 显著更差（p=0.01766，宏 F1 低 0.906pp），宏 F1 均值也低 0.081pp。报告应写“单 seed 有小幅显著增益，但多 seed 方向不一致、均值接近 0，未形成稳定优势”。SE 平均测试准确率仍高于 CBAMNet（98.314% vs 97.920%），但 CBAM-Channel 的多 seed 复验仍缺失。

结果文件：`runs/se/repeats/summary.md`、`summary.json`、`runs.csv`、`predictions/`；汇总脚本 `scripts/compare_se_repeats.py`；补跑训练目录 `runs/repeats/seed_123/tsr_se/`、`runs/repeats/seed_2024/tsr_se/`。
