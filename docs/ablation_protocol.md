# CBAM 消融实验方案

## 1. 实验问题

在相同的 TSR-BaseCNN 骨干、数据划分和训练策略下，回答三个问题：

1. CBAM 的增益来自通道注意力、空间注意力，还是两者组合？
2. 把注意力放在所有 stage 上是否有必要？
3. 只在下采样程度更高、语义更强的 stage 3/4 或仅 stage 4 加注意力，能否保留收益并减少参数？

当前只针对 CBAM 做消融，不改动 TSR-MSNet。

## 2. 控制变量

- 数据：GTSRB 官方训练集/测试集，训练集每类最多 200 张（7,968 张），验证集 5,328 张，测试集 12,630 张。
- 输入：64×64 RGB；不做水平翻转，避免破坏交通标志左右方向语义。
- 骨干：`TSRBackbone`，通道宽度 `(32, 64, 128, 256)`，GAP 后接 256 维隐藏层 + dropout 0.3 的分类头。
- 优化：30 epochs，batch size 128，AdamW（lr=1e-3，weight decay=1e-4），cosine 学习率，label smoothing 0.1。
- 随机性：当前只跑 `seed=42`；每个变体与基线共享该 seed 的训练/验证清单、子集、初始化、数据顺序与增强随机性。
- 选择检查点：按验证集 accuracy 选择最佳 epoch；最终指标在完整测试集上计算。

## 3. 变体定义

| 规范名称 | 命令行别名 | 注意力位置 | 注意力类型 | 参数量 |
|---|---|---|---|---:|
| TSR-BaseCNN | `tsr_base` | 无 | 无 | 1,250,059 |
| TSR-CBAMNet | `tsr_cbam` | stage 1–4，每 stage 末尾 | 通道 + 空间 | 1,261,331 |
| TSR-CBAM-ChannelNet | `tsr_cbam_channel` | stage 1–4，每 stage 末尾 | 仅通道 | 1,260,939 |
| TSR-CBAM-SpatialNet | `tsr_cbam_spatial` | stage 1–4，每 stage 末尾 | 仅空间 | 1,250,451 |
| TSR-CBAM-Stage4Net | `tsr_cbam_stage4` | 仅 stage 4 末尾 | 通道 + 空间 | 1,258,349 |
| TSR-CBAM-Stage34Net | `tsr_cbam_stage34` | stage 3、4 末尾 | 通道 + 空间 | 1,260,495 |

说明：

- 通道注意力：全局平均池化与全局最大池化并行，经共享 MLP（reduction=16）后相加，再经 sigmoid 得到通道权重。
- 空间注意力：沿通道维取平均与最大，拼接为 2 通道后经 7×7 卷积 + sigmoid 得到空间权重。
- 选择 stage 3/4 是因为这两个 stage 的分辨率较低、语义较强，参数量也更容易控制；该选择是本实验的假设，不是既定结论。

## 4. 训练命令

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:TQDM_DISABLE = "1"
.\.venv\Scripts\python.exe -u train.py --model tsr_cbam_channel `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 --num-workers 0 `
  --device cuda --amp --seed 42 --save-confusion-png `
  --output-dir runs\ablation\seed_42\tsr_cbam_channel
```

其余变体替换 `--model` 和 `--output-dir` 即可。`tsr_cbam_spatial`、`tsr_cbam_stage4`、`tsr_cbam_stage34` 使用同样的数据与优化设置。

## 5. 评价与统计分析

- 主指标：完整测试集 accuracy、macro F1、weighted F1、参数量、最佳 epoch、验证–测试差距。
- 配对比较：同一 seed 下，变体预测与同 seed 基线/完整 CBAM 预测逐样本配对，使用精确 McNemar 检验（两侧），给出 `a/b`（一方正确、另一方错误的数量）和 `p` 值。
- 当前只用 `seed=42`，结论是单 seed 的初步证据；不把该结果表述为多 seed 稳定性结论。

汇总：

```powershell
.\.venv\Scripts\python.exe scripts\aggregate_cbam_ablation.py --seeds 42
.\.venv\Scripts\python.exe scripts\paired_cbam_ablation.py --seeds 42
```

配对脚本默认不启用混合精度，与训练结束时的最终评估保持一致；若使用 `--amp`，GPU 卷积的数值差异可能改变个别边界样本的预测。重评估与训练结束时的测试准确率仍可能相差 1/12630 个样本，这是 GPU 非确定性而非数据变化。

## 6. 结果文件

- 训练输出：`runs\ablation\seed_42\<alias>\run_summary.json`、`history.csv`、`best.pt`、`test_metrics.json`、`test_report.csv`、`test_confusion_matrix.csv`
- 汇总：`runs\ablation\summary.md`、`runs\ablation\summary.json`、`runs\ablation\runs.csv`
- 显著性：`runs\ablation\significance.md`、`runs\ablation\significance.json`
- 逐样本预测：`runs\ablation\predictions\seed_42_*.csv`
