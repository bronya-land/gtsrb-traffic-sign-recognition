# GTSRB 交通标志识别：结构修改与对比实验

课程设计代码仓库。任务为在 GTSRB 数据集上比较基线网络、结构改进网络、SE 对照与 CBAM 消融变体；所有模型共用同一数据划分、训练策略和评价流程，保证对比公平。

> **GitHub 发布副本说明**
>
> 本副本保留全部源码、实验配置与最终权重、训练曲线、逐类指标、混淆矩阵、预测结果、对比汇总和文献综述。为控制仓库体积，**未发布** `.venv`、约 616MB 的原始 GTSRB 压缩包／解压图片、论文 PDF 与本机缓存；仅保留划分清单 `data/gtsrb/*.csv`、实验记录 `runs/` 和文献元数据。运行训练／评测前，请先按第 4–5 节下载数据并以 `--no-extract` 生成清单（发布副本已带清单）。下文“当前仓库已解压／已完成”的表述属于原实验环境记录，不代表发布副本包含原始数据。

## 1. 模型一览

| 规范名称 | 模型类 | 结构改动 | 参数量（43 类） |
|---|---|---|---:|
| `TSR-BaseCNN` | `TSRBaseCNN` | 四级 Conv-BN-ReLU + GAP + 两层分类头 | 1,250,059 |
| `TSR-MSNet` | `TSRMultiScaleNet` | 融合 stage2/3/4 的全局平均池化特征（64+128+256 维） | 1,299,211 |
| `TSR-SENet` | `TSRSENet` | 每个 stage 末尾加入标准 SE 通道注意力（Squeeze-Excitation） | 1,260,939 |
| `TSR-CBAMNet` | `TSRCBAMNet` | 每个 stage 末尾加入通道注意力 + 空间注意力（CBAM） | 1,261,331 |

- 可视化名称与代码类一一对应，交替命名便于报告中描述结构图。
- 所有模型共享相同的 backbone、分类头维度、数据增强与优化器配置；没有使用水平翻转，因为交通标志的左右方向有实际含义。
- 参数量由 `scripts/smoke_test.py --json docs/model_params.json` 在 `num_classes=43` 下统计，结果见 `docs/model_params.json`。

## 2. 项目结构

```text
data/
  archives/        # 下载后生成：三个官方 GTSRB 压缩包（MD5 校验）
  raw/GTSRB/       # 下载后生成：解压后的官方目录树（未随仓库发布）
  gtsrb/           # 已随仓库发布的 train/val/test 清单（另有 split_summary.json 等）
docs/
  model_params.json
  ablation_protocol.md # CBAM 组件/位置消融方案
  se_protocol.md   # SE-Net 对照实验协议
  literature/      # 文献综述与阅读索引、references.bib
literature/        # 文献阅读索引与元数据（PDF 未随仓库发布）
tools/literature/  # 文献检索、下载与校验辅助脚本
tsr/
  models.py        # BaseCNN / MSNet / SENet / CBAMNet 及消融变体与公共层
  data.py          # 清单数据集、训练/验证变换、按类抽样
  metrics.py       # 混淆矩阵、accuracy、macro/weighted P/R/F1
  engine.py        # 前向评估、保存指标与混淆矩阵
  utils.py         # 随机种子、设备、检查点、计时
scripts/
  prepare_gtsrb.py # 官方/Kaggle GTSRB -> train/val/test CSV
  download_gtsrb.py# 官方三个压缩包下载、断点续传、MD5 校验
  smoke_test.py    # 模型前向、变换与指标自检
  verify_dataset.py# 真实数据清单、标签、图片与 GPU 前向自检
  compare_se.py    # SE 与基线/CBAM 的测试集对照汇总与配对检验
train.py           # 训练 + 验证 + 测试一站式入口
evaluate.py        # 从 checkpoint 重新评测
requirements.txt
```

## 3. Python 依赖

推荐使用独立虚拟环境（Python 3.9–3.11，本项目在 Python 3.9.10 上测试通过）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 有 NVIDIA GPU 时，建议先按 https://pytorch.org/get-started/locally/
# 选择与本机驱动匹配的 CUDA 版本单独安装 torch / torchvision，再安装其余依赖。
pip install "torch>=2.0" "torchvision>=0.15"
pip install -r requirements.txt
```

依赖清单（测试时使用的版本，版本号供参考，不必严格相同）：

| 包 | requirements 约束 | 本地测试版本 |
|---|---|---|
| torch | `>=2.0` | `2.1.0+cu121` |
| torchvision | `>=0.15` | `0.16.0+cu121` |
| numpy | `>=1.23,<2.0` | `1.26.4` |
| Pillow | `>=9.5` | `11.3.0` |
| tqdm | `>=4.64` | `4.70.1` |
| matplotlib | `>=3.6` | `3.9.4` |
| requests | `>=2.28` | `2.28.1` |

说明：如果先执行 `pip install -r requirements.txt`，torch 也会被安装；但 GPU 用户最好先按官网命令装好匹配 CUDA 的 torch/torchvision，再执行 requirements，避免拉到不适合驱动的版本。

安装 torch 时 pip 可能会自动拉取 numpy 2.x，而 torch 2.1.0 是按 numpy 1.x 编译的。若看到 `Failed to initialize NumPy: _ARRAY_API not found` 之类的警告，请立即执行 `pip install -r requirements.txt`（其中 `numpy>=1.23,<2.0` 会将其降级），或单独执行 `pip install "numpy>=1.23,<2.0"`。

## 4. 数据集下载（官方 GTSRB）

官方说明页：<https://benchmark.ini.rub.de/gtsrb_dataset.html>

三个压缩包可直接用浏览器下载。发布副本不包含大体积原始数据；下载后请将压缩包放到 `data/archives/`，或直接用下面的脚本下载／解压。原实验环境的 MD5 校验结果如下：

| 文件 | 链接 | MD5 |
|---|---|---|
| 训练集 | <https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB-Training_fixed.zip> | `513f3c79a4c5141765e10e952eaa2478` |
| 测试图像 | <https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip> | `c7e4e6327067d32654124b0fe9e82185` |
| 测试标签 | <https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip> | `fe31e9c9270bbcd7b84b7f21a9d9d9e5` |

也可以让脚本下载（支持断点续传和 MD5 校验）：

```powershell
python scripts/download_gtsrb.py --list   # 只打印链接
python scripts/download_gtsrb.py --out-dir data/archives   # 下载到 data/archives/
```

如果官方服务器较慢，可登录 Kaggle 下载镜像：
<https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign>

## 5. 准备清单

下载并解压到 `data/raw/GTSRB/` 后，可直接按现有划分清单运行（`--no-extract` 表示不再扫描/解压 zip；发布副本的 `data/gtsrb/` 已带生成好的清单）：

```powershell
python scripts/prepare_gtsrb.py --no-extract
```

如果需要重新解压，可把 `data/archives/` 中的三个 zip 解压到 `data/raw/` 后去掉 `--no-extract`，或直接运行默认命令让脚本自动解压。脚本会识别官方 GTSRB 目录（`GTSRB/Training`、`GTSRB/Final_Test`、`GT-final_test.csv`）或 Kaggle 目录（`Train`、`Test`、`Test.csv`），按类别分层把训练集划成 80% train / 20% val，测试集使用官方测试集。输出的 `data/gtsrb/train.csv`、`val.csv`、`test.csv` 为 `path,label` 两列，路径相对于 `data/raw/`。

## 6. 训练与评测

```powershell
# 基线
python train.py --model tsr_base --output-dir runs/tsr_base

# 改进 1：多尺度特征融合
python train.py --model tsr_ms --output-dir runs/tsr_ms

# 改进 2：CBAM 注意力
python train.py --model tsr_cbam --output-dir runs/tsr_cbam

# 对照：标准 SE 通道注意力
python train.py --model tsr_se --output-dir runs/se/seed_42/tsr_se
```

默认配置为：64×64 输入、30 个 epoch、batch size 128、AdamW（lr=1e-3，weight decay=1e-4）、cosine 学习率、label smoothing=0.1、dropout=0.3、按验证集 accuracy 选择最佳检查点、早停 patience=8。所有模型使用相同设置。

训练结束会在输出目录生成：

- `config.json`：本次实验的完整命令行配置与设备信息
- `history.csv`：逐 epoch 的 train/val loss、acc、macro-F1、学习率
- `best.pt` / `last.pt`：模型检查点
- `val_metrics.json`、`test_metrics.json`：汇总指标
- `val_report.csv`、`test_report.csv`：各类别 precision/recall/F1/support
- `val_confusion_matrix.csv`、`test_confusion_matrix.csv`
- `run_summary.json`：实验摘要

单独用检查点重新评测：

```powershell
python evaluate.py --checkpoint runs/tsr_ms/best.pt
```

快速实验（每类限制样本数）：

```powershell
python train.py --model tsr_ms --train-subset-per-class 100 --val-subset-per-class 20 --epochs 10 --output-dir runs/quick_ms
```

在 Windows 上如果 `DataLoader` 报 `PermissionError: [WinError 5]`（多进程创建管道被限制），加 `--num-workers 0` 即可用单进程加载；数值结果不受影响，只是数据加载更慢。

## 7. 当前验证状态

（2026-12-17 数据与依赖检查已通过）

- `.venv`：Python 3.9.10、torch 2.1.0+cu121、torchvision 0.16.0+cu121、numpy 1.26.4，CUDA 可用（NVIDIA GeForce RTX 4050 Laptop GPU）。
- 三个官方压缩包 MD5 校验通过；训练集压缩包本身为 26,640 张（官方竞赛子集），测试集 12,630 张且标签与 `GT-final_test.csv` 完全一致。
- `python scripts/prepare_gtsrb.py --no-extract` 已生成：train 21,312、val 5,328、test 12,630，43 个类别全部覆盖；`train/val/test` 互不重叠，所有清单路径存在。
- `python scripts/verify_dataset.py` 已通过：随机抽检 215 张图片全部可解码，真实训练批次 `(128, 3, 64, 64)` 在 CUDA 上通过 `TSRBaseCNN` 前向，输出 `(128, 43)`。
- `python scripts/smoke_test.py` 已通过：模型前向输出均为 `(N, 43)`，参数量与上表一致，变换和数据管线输出正确，混淆矩阵/指标实现自检通过。
- 已用自建的极小 GTSRB 格式样本跑通 `prepare_gtsrb.py → train.py → evaluate.py` 全流程，包括 CPU、CUDA 和 AMP 路径。
- 正式对比实验的训练结果、混淆矩阵与测试集指标将保存在 `runs/` 下；报告中的准确率等结果应以真实训练输出为准，不要预先编造。

## 8. 首轮对比实验结果（seed=42）

正式实验命令（三个模型并行 launch，配置完全相同）：

```powershell
python train.py --model tsr_base --train-subset-per-class 200 --epochs 30 --batch-size 128 --num-workers 0 --device cuda --amp --seed 42 --save-confusion-png --output-dir runs/tsr_base
python train.py --model tsr_ms   --train-subset-per-class 200 --epochs 30 --batch-size 128 --num-workers 0 --device cuda --amp --seed 42 --save-confusion-png --output-dir runs/tsr_ms
python train.py --model tsr_cbam --train-subset-per-class 200 --epochs 30 --batch-size 128 --num-workers 0 --device cuda --amp --seed 42 --save-confusion-png --output-dir runs/tsr_cbam
```

训练集按类别分层抽样，每类最多 200 张，实际 7,968 张；验证集 5,328 张；测试集为完整官方测试集 12,630 张。按验证集准确率选择最佳 checkpoint 后再测试：

| 模型 | 参数量 | 最佳 epoch | 验证准确率 | 测试准确率 | 测试宏 F1 | 测试加权 F1 | 验证-测试差距 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 1,250,059 | 27 | 99.79% | 98.15% | 97.52% | 98.15% | 1.64 pp |
| TSR-MSNet | 1,299,211 | 28 | 99.89% | 98.32% | 97.48% | 98.33% | 1.57 pp |
| TSR-CBAMNet | 1,261,331 | 25 | 99.83% | 97.48% | 96.40% | 97.49% | 2.35 pp |

进一步做同一测试集上的成对 McNemar 检验：

| 对比 | 基线独占正确 a | 模型独占正确 b | 准确率差 | 精确 p 值 |
|---|---:|---:|---:|---:|
| TSR-MSNet vs TSR-BaseCNN | 91 | 113 | +0.17 pp | 0.1413 |
| TSR-CBAMNet vs TSR-BaseCNN | 168 | 84 | -0.67 pp | 1.32e-7 |

结论（以测试集为准，不能只看验证集）：

- TSR-MSNet 的测试准确率略高 0.17 个百分点，但 McNemar p=0.1413，不足以判定为稳定的结构优势；宏 F1 反而略低 0.04 个百分点。
- TSR-CBAMNet 在验证集上接近 MSNet，但在完整测试集上准确率下降 0.67 个百分点、宏 F1 下降 1.12 个百分点，且差异显著（p<0.001），说明当前 CBAM 插入方式在训练/测试域差异下泛化较差。
- 三个模型验证集准确率都接近 99.8%，而测试集只有 97.5%–98.3%，存在明显的 train/test 域差异；后续报告必须如实呈现这一差距。
- 这是单随机种子的首轮实验；第 9 节已补 seed=123/2024。多 seed 结果显示基线的平均测试准确率最高，MSNet/CBAMNet 的平均值均低于基线，因此第 8 节的单 seed 排名不能作为最终结论，报告应以第 9 节为主。

结果文件：

- `runs/comparison.md`、`runs/comparison.csv`、`runs/comparison.json`：三模型对比表、类别级差异、主要混淆。
- `runs/significance.md`、`runs/significance.json`：McNemar 检验结果。
- 每个 `runs/tsr_*` 下有 `history.csv`、`best.pt`、`test_metrics.json`、`test_report.csv`、`test_confusion_matrix.csv`、`test_confusion_matrix.png` 等。
- 重新生成汇总：`python scripts/summarize_runs.py`；重新跑显著性检验：`python scripts/paired_significance.py --amp`。

## 9. 多随机种子重复实验（seed=42/123/2024）

为估计训练随机性，以 seed=42 作为首轮，补跑 seed=123 和 seed=2024。每个 seed 下三个模型共享同一份训练/验证清单、同一份每类最多 200 张的训练子集和同一份测试集；seed 控制模型初始化、数据顺序、增强随机性及每类子集抽样。每个模型重复 3 次，下表为均值 ± 样本标准差（n=3，单位 %）：

| 模型 | 验证准确率 | 测试准确率 | 测试宏 F1 | 测试加权 F1 | 最佳 epoch |
|---|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 99.844 ± 0.043 | 98.253 ± 0.116 | 97.780 ± 0.261 | 98.258 ± 0.117 | 27.3 ± 0.6 |
| TSR-MSNet | 99.850 ± 0.033 | 97.899 ± 0.399 | 96.794 ± 0.595 | 97.907 ± 0.400 | 26.7 ± 1.2 |
| TSR-CBAMNet | 99.831 ± 0.019 | 97.920 ± 0.388 | 96.828 ± 0.380 | 97.935 ± 0.391 | 25.3 ± 0.6 |

逐 seed 的测试准确率：

| 模型 | seed=42 | seed=123 | seed=2024 | 均值 ± 标准差 |
|---|---:|---:|---:|---:|
| TSR-BaseCNN | 98.147 | 98.234 | 98.377 | 98.253 ± 0.116 |
| TSR-MSNet | 98.321 | 97.530 | 97.846 | 97.899 ± 0.399 |
| TSR-CBAMNet | 97.482 | 98.060 | 98.219 | 97.920 ± 0.388 |

相对同 seed 基线的配对差异（单位百分点 pp）：

| 对比 | seed=42 | seed=123 | seed=2024 | 均值 ± 标准差 | 准确率为正的 seed 数 |
|---|---:|---:|---:|---:|---:|
| TSR-MSNet vs TSR-BaseCNN | +0.174 | -0.705 | -0.530 | -0.354 ± 0.465 | 1/3 |
| TSR-CBAMNet vs TSR-BaseCNN | -0.665 | -0.174 | -0.158 | -0.333 ± 0.288 | 0/3 |

结论：

- **平均测试准确率排序为 TSR-BaseCNN > TSR-CBAMNet > TSR-MSNet**，基线在 3 个 seed 中的平均测试准确率最高；首轮 seed=42 中 MSNet 的 +0.17 pp 只是单次结果，不能复现为稳定优势。
- TSR-MSNet 仅在 3 个 seed 中的 1 个高于基线，平均准确率低 0.354 pp，平均宏 F1 低 0.985 pp；其测试准确率标准差 0.399，是基线的约 3.4 倍，说明对初始化和训练子集更敏感。
- TSR-CBAMNet 在 3 个 seed 中测试准确率全部低于同 seed 基线，平均低 0.333 pp，平均宏 F1 低 0.952 pp；虽然各 seed 的下降幅度不同（-0.158 到 -0.665 pp），但方向一致。
- 验证集上三个模型的平均准确率几乎相同（99.83%–99.85%），而测试集均值相差约 0.33–0.35 pp，验证集排名不能替代测试集结论。
- n=3 时样本标准差本身波动很大，不宜仅凭均值±标准差做显著性断言；但“CBAMNet 三个 seed 均低于基线、MSNet 只有 1/3 高于基线、基线方差最小”足以说明：当前证据不支持两个改进结构优于基线，报告应以此为主要结论。
- 多 seed 结果文件：`runs/repeats/summary.md`、`runs/repeats/summary.json`、`runs/repeats/runs.csv`；汇总脚本：`scripts/aggregate_repeats.py`。

## 10. CBAM 单 seed 消融（seed=42）

方案细节见 `docs/ablation_protocol.md`。本轮**只运行 seed=42**，目的是把完整 CBAM 拆成通道/空间两个组件和不同插入位置，判断其增益或损失来自哪里；同一 seed 下所有变体共享训练/验证清单、每类最多 200 张训练子集、初始化、数据顺序与增强随机性。当前 n=1，结果只作初步比较，不估计 seed 间方差。

### 10.1 主结果

| 变体 | 参数量 | 最佳 epoch | 验证准确率 | 测试准确率 | 测试宏 F1 | 相对基线准确率 |
|---|---:|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 1,250,059 | 27 | 99.794% | 98.147% | 97.519% | — |
| TSR-CBAM-ChannelNet | 1,260,939 | 30 | 99.775% | 97.482% | 96.392% | -0.665 pp |
| TSR-CBAM-SpatialNet | 1,250,451 | 20 | 99.906% | 98.226% | 97.280% | +0.079 pp |
| TSR-CBAMNet（完整 CBAM） | 1,261,331 | 25 | 99.831% | 97.482% | 96.400% | -0.665 pp |
| TSR-CBAM-Stage34Net | 1,260,495 | 22 | 99.812% | 97.664% | 96.740% | -0.483 pp |
| TSR-CBAM-Stage4Net | 1,258,349 | 27 | 99.831% | 98.100% | 97.242% | -0.048 pp |

其中 ChannelNet 只保留 CBAM 的通道分支，SpatialNet 只保留空间分支；Stage34Net 只在 stage 3/4 加完整 CBAM，Stage4Net 只在 stage 4 加完整 CBAM。

### 10.2 同 seed 成对 McNemar 检验

以同 seed 的测试集逐样本预测配对，a=参照模型正确而对比模型错误，b=参照模型错误而对比模型正确。

| 对比 | a | b | 准确率差(pp) | 精确 p |
|---|---:|---:|---:|---:|
| ChannelNet vs BaseCNN | 193 | 108 | -0.673 | 1.10e-06 |
| SpatialNet vs BaseCNN | 123 | 132 | +0.071 | 0.6165 |
| Stage34Net vs BaseCNN | 176 | 114 | -0.491 | 3.25e-04 |
| Stage4Net vs BaseCNN | 124 | 117 | -0.055 | 0.6992 |
| ChannelNet vs CBAMNet | 144 | 144 | +0.000 | 1.00 |
| SpatialNet vs CBAMNet | 73 | 167 | +0.744 | 1.20e-09 |
| Stage34Net vs CBAMNet | 128 | 151 | +0.182 | 0.1877 |
| Stage4Net vs CBAMNet | 116 | 194 | +0.618 | 1.11e-05 |

完整 CBAMNet 与 BaseCNN 在首轮已做配对检验：a=168，b=84，p=1.32e-07。表中差值来自独立重评估；GPU 卷积的非确定性使个别模型与训练结束时保存的测试准确率相差 1/12630 个样本，不影响显著性方向。

### 10.3 初步解释

- **CBAM 的通道分支是当前实现中损失的主要来源之一**：四个 stage 都加 CBAM 通道分支时，测试准确率与完整 CBAM 相同（均为 97.482%），比基线低 0.665 pp（p=1.10e-06）。这里说的是 CBAM 通道分支（avg+max 共享 MLP），不是所有通道注意力；标准 SE 的结果见第 11 节。
- **空间注意力单独使用时接近基线**：SpatialNet 测试准确率 98.226%，比基线高 0.079 pp，但配对检验 p=0.6165，不能认为显著优于基线；其宏 F1 仍比基线低 0.240 pp。
- **完整 CBAM 不是两个分支收益的简单相加**：SpatialNet（98.226%）明显高于完整 CBAM（97.482%，p=1.20e-09），说明通道/空间组合在当前网络中存在负向交互或优化困难。
- **插入位置有明显影响**：完整 CBAM 只放在 stage 4 时测试准确率恢复到 98.100%，只放 stage 3/4 时为 97.664%，四个 stage 全加时为 97.482%；浅层 stage 可能是敏感位置。但即使 Stage4Net 也没有显著超过基线（p=0.6992），目前没有证据支持 CBAM 带来稳定改进。
- 验证集排名与测试集不一致：SpatialNet 验证准确率最高（99.906%）但测试仅与基线持平；ChannelNet 验证 99.775%、测试最低。因此不能只凭验证集挑结构。
- 这是单 seed 的消融结论，且只覆盖一种 CBAM 定义、一个骨干和一种训练配置；下一步若补 seed=123/2024，应重点检验“通道分支负作用”和“stage4 位置”是否跨 seed 稳定。

### 10.4 复现命令与结果文件

```powershell
.\.venv\Scripts\python.exe scripts\aggregate_cbam_ablation.py --seeds 42
.\.venv\Scripts\python.exe scripts\paired_cbam_ablation.py --seeds 42
```

- 汇总：`runs/ablation/summary.md`、`runs/ablation/summary.json`、`runs/ablation/runs.csv`
- 显著性：`runs/ablation/significance.md`、`runs/ablation/significance.json`
- 各变体：`runs/ablation/seed_42/<alias>/`（`best.pt`、`history.csv`、`run_summary.json`、`test_metrics.json`、`test_report.csv`、`test_confusion_matrix.csv` 等）

## 11. SE-Net 首轮普通对照实验（seed=42）

在完整 CBAM 没有增益的背景下，额外做一个标准 SE 的普通对照实验：不改变 backbone、不改变训练配置，只把每个 stage 末尾的注意力换成标准 Squeeze-and-Excitation。实验协议见 `docs/se_protocol.md`。本节报告首轮 **seed=42** 的结果；seed=123/2024 的多 seed 复验见第 12 节，复验后结论以第 12 节为准。

模型使用全局平均池化 → 两层 FC（`C→C/16→C`，无偏置）→ ReLU → Sigmoid，对通道逐元素加权；四个 stage 均加入，参数量 1,260,939。SE 与 CBAM 的通道分支参数预算相同，但 SE 只使用平均池化描述符，CBAM 通道分支使用平均池化和最大池化的共享 MLP。

训练命令：

```powershell
.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 42 `
  --save-confusion-png --output-dir runs\se\seed_42\tsr_se
```

### 11.1 主结果

| 模型 | 参数量 | 最佳 epoch | 验证准确率 | 测试准确率 | 测试宏 F1 | 相对基线准确率 |
|---|---:|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 1,250,059 | 27 | 99.794% | 98.147% | 97.519% | — |
| TSR-SENet | 1,260,939 | 25 | 99.850% | 98.448% | 97.985% | +0.301 pp |
| TSR-CBAM-ChannelNet | 1,260,939 | 30 | 99.775% | 97.482% | 96.392% | -0.665 pp |
| TSR-CBAMNet | 1,261,331 | 25 | 99.831% | 97.482% | 96.400% | -0.665 pp |

表中为训练结束时保存的测试指标；SE 相对基线的宏 F1 提升为 +0.465 pp。

### 11.2 同 seed 配对 McNemar 检验

以同一测试集的逐样本预测配对，a=参照模型正确而对比模型错误，b=参照模型错误而对比模型正确。

| 对比 | a | b | 准确率差(pp) | 精确 p |
|---|---:|---:|---:|---:|
| SENet vs BaseCNN | 76 | 113 | +0.293 | 0.008653 |
| SENet vs CBAM-ChannelNet | 72 | 194 | +0.966 | 4.19e-14 |
| SENet vs CBAMNet | 65 | 187 | +0.966 | 7.26e-15 |

配对检验来自独立重新评估：BaseCNN 重评估为 12,397/12,630（98.155%），SENet 为 12,434/12,630（98.448%）。与训练结束时保存值相比，BaseCNN 多 1 个正确样本；这是 GPU 卷积非确定性造成的边界样本差异。主表采用训练保存值，配对检验采用统一重评估值；两种口径下 SENet 相对基线的准确率差分别约为 +0.301 pp 和 +0.293 pp，方向一致。

### 11.3 结论与解释

- **SE 带来了小幅但统计显著的增益**：测试准确率从 98.147% 提升到 98.448%（训练保存值 +0.301 pp；统一重评估 +0.293 pp，McNemar p=0.008653），宏 F1 从 97.519% 提升到 97.985%（+0.465 pp）。在当前单 seed、小训练子集设置下，这是目前唯一一个配对检验显著优于基线的注意力变体。
- **SE 明显优于 CBAM 的通道分支**：两者参数量相同（1,260,939），但 SENet 比 CBAM-ChannelNet 高 0.966 pp（p=4.19e-14）。至少在这个实现中，CBAM 通道分支的 “avg+max 共享 MLP” 并不比标准 SE 的 “只做 avg 池化的两层门控” 更好；这也说明“通道注意力无效”的结论不适用于标准 SE。
- **SE 也明显优于完整 CBAM**：与 CBAMNet 相比 +0.966 pp（p=7.26e-15），和前面“完整 CBAM 在当前配置下为负增益”的结论一致。
- **仍需谨慎**：提升幅度只有约 0.3 pp（测试集多分对约 37 张），且只有 seed=42 一次运行；不能据此宣称 SE 一定普遍优于基线。**第 12 节补跑 seed=123/2024 后，SE 相对基线的准确率增益并不稳定（2/3 个 seed 为正，均值仅 +0.061 pp，宏 F1 均值反而低 0.081 pp），因此“SE 稳定优于基线”不能作为最终结论。** 同时保留“CBAM 在当前配置下没有增益”的结论。
- SE 与 CBAM 的差异不只是一项：SE 使用独立的 FC 和 avg-only 描述符，CBAM 通道分支使用 avg+max 池化和共享 MLP。因此本实验支持的是“在本次实现中，标准 SE 形式比 CBAM 通道分支更好”，不是对 SE 与 CBAM 所有变体的普遍断言。

结果文件：

- 汇总与检验：`runs/se/summary.md`、`runs/se/summary.json`
- 预测文件：`runs/se/predictions/seed_42_*.csv`
- 训练输出：`runs/se/seed_42/tsr_se/`
- 复现脚本：`scripts/compare_se.py`
- 多 seed 复验（第 12 节）：`runs/se/repeats/summary.md`、`scripts/compare_se_repeats.py`

## 12. SE-Net 多随机种子复验（seed=42/123/2024）

为检验第 11 节的单 seed 结论是否可重复，按相同配置补跑了 seed=123 与 seed=2024。三个 seed 下 Base 与 SE 共享同一份训练/验证清单、同一份每类最多 200 张的训练子集、初始化、数据顺序与增强随机性；seed 控制模型初始化、数据顺序、增强随机性和子集抽样。测试集为完整官方测试集（12,630 张）。本节的 SE 复验单独汇总，不并入第 9 节的三模型多 seed 表。

补跑命令：

```powershell
.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 123 `
  --save-confusion-png --output-dir runs\repeats\seed_123\tsr_se

.\.venv\Scripts\python.exe train.py --model tsr_se `
  --train-subset-per-class 200 --epochs 30 --batch-size 128 `
  --num-workers 0 --device cuda --amp --seed 2024 `
  --save-confusion-png --output-dir runs\repeats\seed_2024\tsr_se
```

复验汇总命令：

```powershell
.\.venv\Scripts\python.exe scripts\compare_se_repeats.py
```

### 12.1 逐 seed 结果

| Seed | 模型 | 参数量 | Best epoch | Val Acc | Test Acc | Macro F1 | ΔTest Acc vs Base |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | TSR-BaseCNN | 1,250,059 | 27 | 99.794% | 98.147% | 97.519% | — |
| 42 | TSR-SENet | 1,260,939 | 25 | 99.850% | 98.448% | 97.985% | +0.301 pp |
| 123 | TSR-BaseCNN | 1,250,059 | 27 | 99.869% | 98.234% | 97.779% | — |
| 123 | TSR-SENet | 1,260,939 | 28 | 99.775% | 98.409% | 97.975% | +0.174 pp |
| 2024 | TSR-BaseCNN | 1,250,059 | 28 | 99.869% | 98.377% | 98.041% | — |
| 2024 | TSR-SENet | 1,260,939 | 23 | 99.756% | 98.084% | 97.135% | -0.293 pp |

### 12.2 均值 ± 样本标准差（n=3）

| 模型 | 参数量 | Val Acc | Test Acc | Macro F1 | Test Weighted F1 | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| TSR-BaseCNN | 1,250,059 | 99.844 ± 0.043 | 98.253 ± 0.116 | 97.780 ± 0.261 | 98.258 ± 0.117 | 27.3 ± 0.6 |
| TSR-SENet | 1,260,939 | 99.794 ± 0.050 | 98.314 ± 0.200 | 97.698 ± 0.487 | 98.309 ± 0.209 | 25.3 ± 2.5 |

### 12.3 同 seed 配对 McNemar 检验

| Seed | Base 正确 | SE 正确 | a | b | Δ(pp) | 精确 p |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 12397/12630 | 12434/12630 | 76 | 113 | +0.293 | 0.008653 |
| 123 | 12408/12630 | 12429/12630 | 87 | 108 | +0.166 | 0.1519 |
| 2024 | 12425/12630 | 12388/12630 | 134 | 97 | -0.293 | 0.01766 |

相对基线的训练保存值测试准确率差为 +0.301、+0.174、-0.293 pp（均值 +0.061 ± 0.313 pp，2/3 个 seed 为正）；统一重评估后为 +0.293、+0.166、-0.293 pp（均值 +0.055 ± 0.308 pp）。逐 seed 的 p 值没有做跨 seed 合并；同一测试集上的多次检验也不相互独立。

### 12.4 结论

- **复验没有支持“SE 稳定优于基线”**：三个 seed 中只有两个为正，平均测试准确率仅高 0.061 pp，标准差 0.313 pp；seed=2024 上 SE 比基线低 0.293 pp，配对检验 p=0.01766（显著更差）。
- **宏 F1 的平均值反而更低**：SE 97.698 ± 0.487 对 Base 97.780 ± 0.261，平均低 0.081 pp；seed=2024 上低 0.906 pp。也就是说，SE 在提升多数类/整体准确率方面并不稳定，对小类 F1 也没有稳定收益。
- **验证集也没有显示 SE 更优**：SE 平均验证准确率 99.794 ± 0.050，低于 Base 的 99.844 ± 0.043，说明单 seed 的验证优势同样不可靠。
- **对报告的含义**：第 11 节 seed=42 的 +0.301 pp 是单次有利抽样，不能写成“SE 稳定提升”；准确写法是“标准 SE 在该单 seed 下有小幅显著增益，但多 seed 复验方向不一致、均值接近 0，未形成稳定优势”。如果报告必须给出方法优劣排序，在现有多 seed 证据下，BaseCNN 的平均宏 F1 最高（97.780%）；SE 的平均测试准确率虽略高 0.061 pp（98.314% vs 98.253%），但波动更大且 seed=2024 显著下降，不能据此判定稳定优于 Base。SE 的平均测试准确率 98.314% 高于 CBAMNet 的 97.920%，但这是相对 CBAM 的观察，不改变其相对基线不稳定的事实。
- **与 CBAM 的关系**：SE 的平均测试准确率高于 CBAMNet（98.314% vs 97.920%），说明“标准 SE 比当前 CBAM 实现更合理”仍有初步证据；但 SE 的 seed=42 单 seed 配对 p=0.008653 不能外推为稳定优于基线。CBAM-Channel 只有 seed=42，跨 seed 的 SE vs CBAM-Channel 检验仍缺失。

复验结果文件：

- `runs/se/repeats/summary.md`、`runs/se/repeats/summary.json`、`runs/se/repeats/runs.csv`
- `runs/se/repeats/predictions/seed_{42,123,2024}_{tsr_base,tsr_se}.csv`
- 补跑训练：`runs/repeats/seed_123/tsr_se/`、`runs/repeats/seed_2024/tsr_se/`
- 汇总脚本：`scripts/compare_se_repeats.py`
