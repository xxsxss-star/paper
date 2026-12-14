# CICIDS2017 全量测试的训练目标对照

这个实验与[共享模型的四种评分](../full_dataset_scoring/README.md)使用相同的八个原始 CSV、特征预处理、正常流量划分和验证误报预算。两个模型都输入并输出同样的 12 项，都用正常训练流量从头训练。两个模型的初始化、训练批次顺序和超参数相同，重构损失选取的输出维度不同。

| 训练模型 | 优化的重构误差 | 对应评分 |
| --- | --- | --- |
| `all_12` | 平均全部 12 项平方误差 | 全特征 `MSE`、`B_12` |
| `volume_4` | 只平均正反向包数和字节数的 4 项平方误差 | `B_original`、`B_4` |

每种方法用其对应模型在同一批正常验证流量上计算评分尺度和阈值。各自的阈值锁定后，评估全部有效攻击和留出的正常测试流量。

## 在 A100 上运行

```bash
cd /data/zr/paper
source .venv/bin/activate
python -m pip install -r experiments/research_2/full_dataset_scoring/requirements.txt

python -u -m experiments.research_2.aligned_training.run \
  --csv-dir data/cicids2017_full/csv \
  --output outputs/research_2/cicids2017_full_aligned_training_fpr01 \
  --epochs 10 --batch-size 2048 --seed 42 --false-positive-budget 0.01
```

`by_attack_type.csv` 提供逐类别检出和误报数据，`overall.csv` 提供总体二分类指标。两张表的 `training_model` 列标识每种评分使用的模型。`report.json` 记录实际参与损失的特征、数据划分、阈值及尺度。`b_model_all_12.pt` 和 `b_model_volume_4.pt` 分别保存两套权重和对应评分的校准参数。

用相同评分在两次实验之间做对照。将本次的 `B_original` 与共享模型实验中的 `B_original` 比较，`B_4` 也同样比较。两组对照分别说明将训练损失从 12 项改为 4 项后，每种评分的检出与误报变化。
