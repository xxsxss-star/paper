# CICIDS2017 全量测试的遮蔽重构对照

这个实验直接读取官方 `MachineLearningCSV.zip` 解压后的八个 CSV。它复用[全量四种评分实验](../full_dataset_scoring/README.md)的清洗、划分和评价逻辑。正常样本按 12 项输入特征分组，约 60% 训练、20% 验证、20% 测试。所有有效攻击样本进入测试，逐类保留原始攻击标签。

| 评分方式 | 模型能看到的输入 | 重构目标和评分 |
| --- | --- | --- |
| `MSE` | 正反向各 6 项 | B 重构全部 12 项，直接平均平方重构误差。 |
| `B_original` | 正反向各 6 项 | 复用 B 的重构结果。分方向平均包数和字节数误差，各自归一化后取较大值。 |
| `C` | 正向 6 项 | 只预测反向包数和字节数。取这两项预测误差的均值，再归一化。 |
| `D` | 反向 6 项 | 只预测正向包数和字节数。取这两项预测误差的均值，再归一化。 |
| `E` | 复用 C、D | 取 C、D 两个归一化方向分数中的较大值。 |

C、D 的被遮蔽方向只用于计算预测目标，模型输入直接排除对应的 6 项。B、C、D 各训练一次，均只使用正常训练样本。正常验证集分为尺度参考和阈值校准两部分。所有方法分别在同一批校准样本上按 1% 正常误报预算选阈值，包括 E。阈值锁定后才对正常测试流量和全部攻击类别评分。

## 在 A100 上运行

```bash
cd /data/zr/paper
source .venv/bin/activate
python -m pip install -r experiments/research_2/full_dataset_scoring/requirements.txt

python -u -m experiments.research_2.masked_reconstruction.run \
  --csv-dir data/cicids2017_full/csv \
  --output outputs/research_2/cicids2017_full_masked_reconstruction_fpr01 \
  --epochs 10 --batch-size 2048 --seed 42 --false-positive-budget 0.01
```

- `by_attack_type.csv` 包含每种方法在正常类和各攻击类别上的样本数、报警数、未报警数、正确数、错误数及对应的误报或检出率。
- `overall.csv` 包含正常与异常二分类的混淆矩阵、精确率、检出率、误报率、准确率、平衡准确率、F1 和攻击类别等权平均检出率。
- `report.json` 保存训练、划分、清洗、评分尺度和阈值。 `review_models.pt` 保存 B、C、D 的权重与评分参数。
