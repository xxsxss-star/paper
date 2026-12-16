# CICIDS2017 固定五组自编码器

用完整版 CICIDS2017 的 79 个唯一数值特征，训练五个固定组的自编码器。正向其他、反向其他、正向包间隔、反向包间隔、整流公共组分别使用 20、18、5、5、31 列。完整列清单写入运行结果的 `report.json`。

每组在正常训练流量上学习并保存正常重构误差。用有正常和攻击标签的验证集，给每个组计算 ROC-AUC 和约登阈值。五组均参加融合，按各自验证 AUC 除以五组 AUC 之和分配权重。测试时按 Zhou 的式 3–6 把每组重构误差换算成正常分与异常分，再按式 8–9 加权。总异常分高于总正常分时报警。`overall.csv` 中的阈值 0 是这两个加权分数的差值分界。

这是固定融合对照，每条流量都使用五组分数。各组使用现有复现的隐藏层宽度 `32 → 18 → 32` 和训练超参数，两个五列时间组的最窄隐藏层也为 18。原实验的划分清单和 Min-Max 参数用于保证样本和预处理口径一致。

## 在 A100 上运行

在之前的仓库和环境下执行。原复现实验目录需要有 `report.json` 和 `split_manifest.npz`。程序通过 SHA-256 核对 CSV 后恢复划分，默认读取原报告里的 CSV 路径。如果相同的 CSV 搬到了其他目录，可以附加 `--csv-dir /path/to/csv`。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
python -u -m experiments.research_2.zhou_five_groups.run \
  --reference-run outputs/research_2/zhou_cicids2017_seed42
```

默认输出目录为 `outputs/research_2/zhou_five_groups_seed42`。再次运行时用 `--output` 指定一个新目录。

| 文件 | 内容 |
| --- | --- |
| `overall.csv` | 五组法的检出率、误报率、F1、ROC-AUC 和混淆矩阵 |
| `by_attack_type.csv` | 正常流量误报和各攻击类型检出情况 |
| `report.json` | 五组列清单、各组 AUC 和约登阈值、融合权重和划分来源 |
| `models.pt` | 五个模型的权重和正常训练误差参考 |
| `split_manifest.npz` | 本轮实际读取的训练、验证和测试记录 |

和原来使用论文报警规则的结果比较时，打开原目录 `zhou_cicids2017_seed42/overall.csv`，取其中的 `grouped_ae` 行，与新目录的 `zhou_five_groups` 比较。

## 比较按包数跳过包间隔组

训练完成后，在原环境下运行以下命令。程序读取五组实验的 `models.pt` 和 `split_manifest.npz`，复用原权重、Min-Max 参数、各组约登阈值及正常训练误差参考。验证和测试各做一次组内推理，两种方法使用同一份组分数。

```bash
python -u -m experiments.research_2.zhou_five_groups.compare_availability \
  --run-dir outputs/research_2/zhou_five_groups_seed42
```

`zhou_five_groups` 用固定五组。`zhou_five_groups_skip_iat` 在某个方向原始包数不足 2 时，将该方向的包间隔组权重置为 0，其余组权重除以剩余权重之和。正向其他、反向其他和整流公共组每次都参加。两种方法都在总异常分高于总正常分时报警。

默认写到 `outputs/research_2/zhou_five_groups_seed42_iat_availability`。`overall.csv` 并排记录总体指标，`by_attack_type.csv` 记录各攻击类别结果，`report.json` 按正反向时间组是否可用统计样本数和检出、误报数。CSV 搬过位置时可传 `--csv-dir`，重跑可用 `--output` 指定新目录。
