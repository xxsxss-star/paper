# CICIDS2017 传输规模与时间交叉预测

这四个模型检查方向、流量规模与包间隔之间的关系。每次仅向网络输入可见的特征组。使用单条流记录，无需 IP、时间戳、时间窗口或研究一的权重。

| 方法 | 可见输入 | 被遮蔽的预测目标 |
|---|---|---|
| T1 | 正向时间 5 项 | 反向时间 5 项 |
| T2 | 正反向规模 12 项 | 正反向时间 10 项 |
| T3 | 正反向时间 10 项 | 正反向规模 12 项 |
| T4 | 正向规模及时间 11 项 | 反向规模及时间 11 项 |

每个方向的规模包括包数、总字节数、包长最小值、最大值、均值与标准差。时间组为该方向 IAT 的 Total、Mean、Std、Max、Min。T2 仅预测方向内的包间隔统计，不预测 Flow Duration。T3 的 IAT 总和与均值之比可能直接反映包数减一，解释效果时要考虑这种算术关系。

## A100 上拉取代码和准备环境

在已有的仓库和装有 CUDA 版 PyTorch 的虚拟环境中执行。默认使用当前可见的第一张 GPU。建议 Python 3.10–3.12、PyTorch 2.6。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -r experiments/research_2/time_masking/requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

## 下载和校验数据

已有解压后的 8 个 CSV 可以直接跳到下节。支持 85 列 GeneratedLabelledFlows 与 79 列 MachineLearningCSV。每次选择一个目录，避免同时读入两套数据。

```bash
cd /data/zr/paper
mkdir -p data/cicids2017_85
curl -fL --retry 3 -C - \
  -o data/cicids2017_85/GeneratedLabelledFlows.zip \
  'https://cicresearch.ca/CICDataset/CIC-IDS-2017/download.php?file=CIC-IDS-2017%2FCSVs%2FGeneratedLabelledFlows.zip'
python -m experiments.research_2.time_masking.extract_csv \
  --zip-file data/cicids2017_85/GeneratedLabelledFlows.zip \
  --output data/cicids2017_85/csv
```

若返回 403 或网页，可从 [CIC 数据集下载页](https://cicresearch.ca/CICDataset/CIC-IDS-2017/) 在浏览器下载 ZIP，上传到上述位置后单独执行解压命令。解压工具只依赖 Python 标准库，检查压缩包、文件名和所需表头，提取 8 个 CSV 到同一层，拒绝覆盖内容不同的文件。用其他工具解压过的目录可以直接传给 `--csv-dir`，支持递归查找，无需再解压。

## 预检和正式运行

预检只读数据、检查划分和可用时间特征，不训练模型、不写结果。查看输出是否有 BENIGN 和 14 个攻击标签。

```bash
python -m experiments.research_2.time_masking.run --check-only \
  --csv-dir data/cicids2017_85/csv
```

正式运行默认只训练 T1–T4。请选新输出目录，以免覆盖历史实验。

```bash
python -u -m experiments.research_2.time_masking.run \
  --csv-dir data/cicids2017_85/csv \
  --output outputs/research_2/time_masking_seed42 \
  --epochs 10 --batch-size 2048 --seed 42 --false-positive-budget 0.01
```

要找出被旧方法漏掉、新方法发现的具体样本数量，建议在正式运行时选择以下一个选项。训练前可给 `--check-only` 加上同一权重参数做兼容性检查。

- 已有[全量遮蔽对照](../masked_reconstruction/README.md)的 `review_models.pt` 时，追加 `--baseline-checkpoint outputs/research_2/cicids2017_full_masked_reconstruction_fpr01/review_models.pt`。按实际路径调整。只加载原 B、C、D 权重，检查特征顺序和正常训练集的标准化参数，并用本轮验证集重新校准。须使用同一数据来源、同一划分的可信权重，标准化参数相符不能证明样本完全相同。
- 没有可复用权重时，追加 `--with-baselines`，同时重新训练旧 B、C、D 三个网络。以上两个选项都会多输出 MSE、B_original、C、D、E 五组评分。默认不训练旧模型。

## 实验口径

1. 沿用[原全量实验](../full_dataset_scoring/README.md)的清洗和划分。剔除无标签、12 项规模特征非有限或为负的记录。按原顺序对正常流量 12 项 float64 特征做 pandas 哈希，模 100 后分别取 0–59、60–79、80–99 作为训练、验证和测试。相同规模向量同组。所有有效攻击只用于测试。没有时间窗口划分。
2. 每个方向少于 2 个包，或该方向任一时间值非有限或为负，整组时间标为不可用。有效的零间隔保留。对有效值做 log1p 和标准化，只用正常训练集拟合。部分缺失输入填标准化均值 0，目标缺失项不计误差。每行按有效目标维数计算 MSE，训练和评分一致。
3. T1 要求两向时间有效。T2 和 T3 至少要有一个方向的时间有效。T4 即使没有可用时间，也可以借助正向规模预测反向规模。无法评分的行不训练、不触发告警，仍进入测试分母。请结合覆盖率看检出率。
4. 模型为 输入 → 64 → 4 → 64 → 输出，隐藏层 ReLU，Adam 学习率 0.001。正常验证集按种子打乱分半。前半提供每个 T 模型有效分数的 95% 分位数作尺度，后半在可评分正常样本上分别确定 1% 误报预算的阈值。严格大于才报警。测试误报可能偏离预算。

## 结果文件

| 文件 | 重点 |
|---|---|
| `overall.csv` | 各方法总体检出率、正常误报率、宏平均、F1、覆盖率及去除 DDoS、去除全部 DoS 和 DDoS 后的检出率。 |
| `by_attack_type.csv` | 各类别总样本数、可评分数、覆盖率、告警条数、全类及可评分子集的告警率。 |
| `overlap.csv` | 按类别比较两种方法。`right_only` 表示只有右侧报警；对攻击是额外检出，对正常是额外误报。`common_*` 只比较两边都能评分的记录。两种方法取并集需要重新校准，不能直接沿用 1% 预算。 |
| `report.json` | 清洗和划分计数、每轮训练损失、标准化参数、尺度、阈值、输入输出列及版本信息。 |
| `time_models.pt` | 模型权重与本轮预处理、校准参数。 |

可运行 `python -m unittest experiments.research_2.time_masking.test_time_masking`。测试使用合成数据并跳过模型训练。
