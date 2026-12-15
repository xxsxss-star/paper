# 特征分组和多自编码器融合

本实验在现有 CICIDS2017 流量 CSV 上验证 Zhou 等人的按组重构和 AUC 加权融合。原文的 CICIDS2017 方向候选池有 55 项和 53 项，其中含公共字段。这一版使用项目已有的正向 6 项、反向 6 项，每个方向选方差最高的 4、5、6 项作为候选组。自编码器沿用项目结构和训练参数。结果用于比较该机制在相同输入和测试集上是否有效。[论文原文](https://doi.org/10.1049/ell2.70103)

正常样本沿用现有按特征向量分组的训练、验证、测试划分。攻击样本按输入向量哈希分到约 25% 验证和其余测试，相同向量留在同一侧。正常验证集一半与攻击验证集用于方差排名、ROC AUC 和约登阈值，另一半用于独立校准低误报工作点。Min-Max 变换和所有自编码器均仅用正常训练样本拟合。

每个候选模型输入并重构自己的特征组。两个方向各取验证 AUC 最高的一个模型，按 AUC 归一化加权。组内分数按论文公式 3–6，用正常训练误差的经验分布映射到 0–1。误差恰等于约登阈值时取 0.5。如果阈值一侧没有正常训练误差，超出该侧的分数取相应端点 0 或 1。

| 输出方法 | 判决方式 |
| --- | --- |
| `single_AE_Youden` | 单个全特征自编码器以验证集约登阈值判决。 |
| `grouped_AE_paper_rule` | 两组融合后的异常分数超过 0.5 时报警。 |
| `single_AE_fixed_fpr` | 单模型按独立正常验证集的误报预算定阈值。 |
| `grouped_AE_fixed_fpr` | 融合模型按相同误报预算定阈值。 |

## 在 A100 上运行

```bash
cd /data/zr/paper
source .venv/bin/activate

python -u -m experiments.research_2.grouped_autoencoders.run \
  --csv-dir data/cicids2017_full/csv \
  --output outputs/research_2/cicids2017_grouped_autoencoders \
  --epochs 10 --batch-size 2048 --seed 42 --false-positive-budget 0.01
```

结果目录中的 `overall.csv` 和 `by_attack_type.csv` 使用现有指标口径。 `report.json` 记录逐类划分条数、候选组、AUC、阈值和权重。 `grouped_models.pt` 保存单模型、入选的两个分组模型及其评分参数。此前全量实验把攻击全部用于测试，本实验使用独立的攻击验证集，比较应采用本次同表中的单模型基线。
