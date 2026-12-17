# CICIDS2017 固定五组的 AUC 加权与 FlowFuse 对照

从固定五组实验的 `models.pt` 加载五个 AE、Min-Max 参数、组内约登阈值、正常重构误差参考和 AUC 权重。`split_manifest.npz` 恢复原训练、验证和测试记录，程序校验八个 `GeneratedLabelledFlows` CSV 的 SHA-256。

每个划分只做一次五组评分。正向其他、反向其他、正向包间隔、反向包间隔和整流公共五个组都参加。两版使用同一批组级异常分。

| 方法 | 融合与报警 |
| --- | --- |
| `zhou_five_groups` | 按保存的 AUC 权重融合。加权异常分高于加权正常分时报警。 |
| `zhou_five_groups_flowfuse` | 用五维组异常分拟合正常流量的联合分布。每个耦合流用负对数似然的经验排名评分，再均匀平均。用正常和攻击验证流量选取最大化检出率减误报率的阈值。测试分数严格超过阈值时报警。 |

融合模块借鉴 [FlowFuse 第 3.4–3.5 节](https://ijcai.org/proceedings/2026/0332.pdf#page=4)。默认训练四个耦合流，每个有两个双向仿射耦合块，按 2 维与 3 维交替更新。各成员独立抽取 80% 的正常训练流量拟合。标准化参数和排名参考均来自完整的正常训练划分。整流约登阈值是本次实验选择，误报率由各方法的报警结果实测。

## 在 A100 上运行

使用原有 `.venv` 和 CUDA PyTorch。`--run-dir` 传入**已完成的固定五组实验**，目录里应有 `models.pt` 和 `split_manifest.npz`。

```bash
cd /data/zr/paper
git switch main
git pull --ff-only origin main
source .venv/bin/activate
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

python -u -m experiments.research_2.zhou_flowfuse.run \
  --run-dir outputs/research_2/zhou_five_groups_seed42 \
  --output outputs/research_2/zhou_flowfuse_seed42 \
  --device cuda
```

相同的 CSV 搬到新位置时追加 `--csv-dir /path/to/GeneratedLabelledFlows`。重跑时给 `--output` 一个新的目录。`--epochs` 默认每个成员 20 轮，`--batch-size` 默认 4096，`--learning-rate` 默认 0.001，`--ensemble-size` 默认 4。种子默认读取原固定五组检查点。

## 查看结果

| 文件 | 内容 |
| --- | --- |
| `overall.csv` | 两版的验证误报率、测试检出与误报计数和比例、F1、ROC-AUC，以及混淆矩阵。 |
| `by_attack_type.csv` | 两版逐攻击类别的检出和正常流量误报。 |
| `report.json` | 阈值、验证工作点、五组顺序、训练设置、测试结果差值和输入来源。 |
| `models.pt` | 新训练的融合权重、标准化参数和正常训练排名参考。端到端评分使用原五组 AE 和这份融合检查点。 |

先用 `overall.csv` 中的 `zhou_five_groups` 核对旧表的固定五组行。截图对应的 seed 42 结果为验证误报率约 **34.6318%**、测试检出 **247,165** 条、测试误报 **268,096** 条。然后把 `zhou_five_groups_flowfuse` 这一行加到旧表。`report.json` 的 `delta_vs_fixed_five` 按 FlowFuse 减固定五组计算，比例差乘以 100 可读作百分点。

## 对照原始重构误差输入

使用 `--compare-inputs` 增加原始误差输入对照。每条记录只执行一次五组 AE 推理，包括正反向 IAT 两组。一版将这批 MSE 换成 Zhou 的 0–1 组异常分，另一版直接输入原始 MSE。两版分别拟合 FlowFuse，使用相同的结构、超参数和种子，均在正常训练集上拟合标准化参数。两版各自在同一验证集上选择约登阈值，然后在同一测试集上评估。

```bash
python -u -m experiments.research_2.zhou_flowfuse.run \
  --run-dir outputs/research_2/zhou_five_groups_seed42 \
  --output outputs/research_2/zhou_flowfuse_raw_vs_bounded_seed42 \
  --device cuda --compare-inputs
```

结果表新增 `zhou_five_groups_flowfuse_raw_errors`，可与 `zhou_five_groups_flowfuse`（旧版有界组分数输入）及 `zhou_five_groups`（AUC 融合基线）并排比较。`report.json` 的 `delta_raw_vs_bounded` 记录原始误差输入减有界分数输入的指标差值。每次运行仍需使用新的输出目录。
