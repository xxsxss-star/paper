# CICIDS2017 全量测试的四种评分

这个实验比较一个普通自编码器的四种异常评分。它读取官方 `MachineLearningCSV.zip` 解压后的八个 CSV，使用每条流量的正向 6 项和反向 6 项特征。正常样本按输入特征向量分组，约 60% 用于训练、20% 用于验证、20% 用于测试。所有有效攻击样本都进入测试，并保留原始攻击标签。实验直接给测试流量评分。

模型只训练一次，在正常训练集上拟合 `log1p` 后的特征标准化参数，并最小化全部 12 项的平均平方重构误差。正常验证集分为分数归一化的参考部分和阈值校准部分。四组共享同一批样本和同一份重构误差，每组分别在校准部分按 1% 的误报预算选阈值。

| 评分 | 从同一个模型的 12 项平方误差计算 |
| --- | --- |
| `MSE` | 直接平均全部 12 项，作为基础基线。 |
| `B_original` | 正反向各平均包数和字节数的误差，各自除以该方向正常参考误差的第 95 百分位数，再取较大方向分数。 |
| `B_4` | 包数和字节数的误差各自除以对应特征正常参考误差的第 95 百分位数，正反向分别平均后取较大方向分数。 |
| `B_12` | 沿用 `B_4` 的汇总方式，正反向分别使用全部 6 项。 |

## 在 A100 上运行

从仓库根目录执行。虚拟环境需要已有 CUDA 版 PyTorch。数据目录可以是 `MachineLearningCVE`，也可以是它的上级解压目录。

```bash
cd /data/zr/paper
source .venv/bin/activate
python -m pip install -r experiments/research_2/full_dataset_scoring/requirements.txt

python -u -m experiments.research_2.full_dataset_scoring.run \
  --csv-dir data/cicids2017_full/csv \
  --output outputs/research_2/cicids2017_full_four_scores_fpr01 \
  --epochs 10 --batch-size 2048 --seed 42 --false-positive-budget 0.01
```

| 输出文件 | 内容 |
| --- | --- |
| `by_attack_type.csv` | 每个方法对每个原始攻击类别的样本数、报警数、未报警数、检出率和漏检率。正常类报告误报率和正确放行率。 |
| `overall.csv` | 把攻击合并为异常后的混淆矩阵、精确率、检出率、误报率、准确率、平衡准确率、F1 和攻击类别等权平均检出率。 |
| `report.json` | 数据清洗计数、划分、训练参数、参考误差尺度和各组阈值。 |
| `b_model.pt` | 共享的模型权重、特征预处理和各组评分参数。 |

再次运行时给 `--output` 指定新的目录。
