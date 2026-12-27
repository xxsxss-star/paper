# E2 支持域估计消融 · DoS / seed 42

固定原始 E1 C4（CB-CE + SupCon）、68 维 E0 数据和 q = 0.95。无重采样、训练或 K5 选点。四组共享同一批特征、分类器预测与测试样本。

| 组别 | 训练集估计中心 | 验证集估计半径 |
|---|---|---|
| B1 | 全部 | 全部 |
| B2 | 分类正确 | 全部 |
| B3 | 全部 | 分类正确 |
| B4 | 分类正确 | 分类正确 |

估计时按真实类别分组。归一化特征的均值再归一化得到中心，半径取到本类中心的欧氏距离的第 95 百分位（higher）。全部验证样本参与评价。四组冻结后才读取测试集。按预测类别判断，距离不超过半径时接纳。异常分数为距离减半径，越大越异常。缺少可估计样本时记录 unavailable，不切换规则。

## A100 运行

沿用原环境。默认读取 `data/research_1/e0_85_68d/dos/seed_42` 和 `outputs/research_1/e1_68d/dos/seed_42/fit/C4` 中的 best.pt、complete.json、frozen.json。可用 --data、--c4、--output 更换路径。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e2.test_e2 -v
  python -u -m experiments.research_1.e2 --check
  python -u -m experiments.research_1.e2
  OUT=outputs/research_1/e2_q95_68d/dos/seed_42
  cat "$OUT/summary/report.md"
)
```

预检只读训练和验证数据。中断后重复执行可校验并复用已完成阶段。避免同一目录并发写入。

## 结果

- summary/report.md 汇总全量和排除训练重合后的结果、逐类半径及正确接纳率。B4 对应 E1 固定分位数实验的 C4。
- summary/metrics.csv 包含各组已知和未知测试指标。summary/classification.csv 仅记录共用的 C4 闭集分类和表征结果。summary/validation.csv 为完整已知验证集指标。
- summary/support.csv 按类别列出估计样本数、使用比例、半径及相对 B1 的中心欧氏位移。locked/boundaries.json 保存冻结中心和半径。
- evaluation/*_decisions.npz 共用样本 ID、标签、特征和预测，各组分别保存 B1_distance、B1_radius、B1_score、B1_out 等字段。−1 表示拒识。
