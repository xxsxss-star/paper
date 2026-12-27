# E5 支持域画法对比 · DoS / seed 42

复用原始 E1 C4（CB-CE + SupCon）权重与 68 维 E0 数据，无重训练。在冻结的同一批 C4 训练嵌入上比较三种支持域“画法”，全部参数与阈值只用已知训练/验证数据确定，测试集在边界锁定后才打开。

| 方法 | 画法 | 已知数据决定规则 |
|---|---|---|
| M0 | 单中心（基线） | 中心取本类全部训练样本归一化均值（B1），半径取本类验证距离分位数 |
| M1 | 每类多中心 | k 从 {2,4,8} 取最小满足稳定性者：两随机种子（42/43，n_init=3）KMeans（≤5 万训练样本）在验证集上 ARI ≥ 0.90 且最小簇占比 ≥ 0.05，否则退回单中心；半径按最近中心分组取验证分位数 |
| M2 | 邻居局部密度 | 距离为到预测类训练样本第 10 近邻的欧氏距离（m=10 依 E4 已知诊断预先固定），半径取本类验证距离分位数 |

统一校准规则（对三种画法完全相同）：在分位数网格 {0.95,…,0.99} 上取最小可行 q，要求验证集已知保留率 ≥ 95% 且验证集正常总误报 ≤ 3%（即 E3-2 的 K2 规则）。异常分数为组距离减组半径，越大越异常；按预测类别判定，分数 ≤ 0 时接纳。M0 为锚点，应与 E3-2 K2 选点一致（q=0.97、测试 far≈3.03%、DoS 拒识≈83.01%）。

前置标签审计（仅验证集）：每类取 M0 中心距离最远的 2% 样本，比较其到本类训练集的第 10 近邻距离与到其他类的最小值。“更像别类”比例高提示脏标签；审计只输出清单，不改变任何边界。

## A100 运行

沿用原环境（scikit-learn 已在依赖中）。默认读取 `data/research_1/e0_85_68d/dos/seed_42` 和 `outputs/research_1/e1_68d/dos/seed_42/fit/C4`。可用 --data、--c4、--output 更换路径。M2 与审计需要全量精确 kNN，在 A100 上预计十几分钟到半小时。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e5.test_e5 -v
  python -u -m experiments.research_1.e5 --check
  python -u -m experiments.research_1.e5
  OUT=outputs/research_1/e5_68d/dos/seed_42
  cat "$OUT/summary/report.md"
)
```

预检只读训练和验证数据（含 M1 聚簇与审计，都不接触测试）。中断后重复执行可校验并复用已完成阶段。避免同一目录并发写入。

## 结果

- summary/report.md：验证集选点、两个子集（全量 / 排除训练重合）下三种画法的已知保留、正确接纳、正常总误报、最差类 CAR、DoS 拒识、AUROC、OSCR 对比表，各类正确接纳率，M1 每类选 k 明细（clusters.csv），标签审计汇总（audit_summary.csv）与逐行清单（audit_rows.csv，含 source_row 可供人工复核）。
- summary/metrics.csv、classification.csv、validation.csv、candidates.csv 为机器可读明细。
- evaluation/*_decisions.npz 保存每种画法的 {M0,M1,M2}_distance/_radius/_score/_out，−1 表示拒识。
- locked/boundaries.json 冻结三种画法的 q、分组半径与验证指标；测试阶段只读取该文件。
