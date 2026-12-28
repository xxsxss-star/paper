# E7-4 · 同一验证误报预算下的近邻对照

DoS / 42 的事后敏感性分析。原 E7 采用 0.01 的分位数步长，四组均选到 0.98，实际测试误报率有差异。本分析细化验证网格，在相同验证 FAR 上限下观察漏放、误报和已知接纳的变化。保留原 E7 主表。

## A100 服务器

在仓库原虚拟环境运行。正式分析使用 CPU，沿用 E7 指标代码及其依赖，无需 GPU、模型权重、原始数据或重新检索。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e7_4.test_e7_4 -v
  python -u -m experiments.research_1.e7_4 --check
  python -u -m experiments.research_1.e7_4
  cat outputs/research_1/e7_4_68d/dos/seed_42/summary/report.md
)
```

默认读取 outputs/research_1/e7_68d/dos/seed_42 下的 locked 和 evaluation。若使用其他目录，给预检和正式运行命令都加 --e7 路径。保留 E7 的 complete.json 和对应版本的 e7/run.py。--check 只打开验证产物，重算原四组各五档的半径、FAR 与 KRR 并核对。正式运行先锁定预算选点，再打开测试产物，复核原 E7 逐条判决，最后重放新阈值。重复运行会检查并复用已完成阶段。若配置或输入版本变更，用 --output 指定新目录。

## 固定协议

- 四组均使用 C4 的原始预测和第 10 近邻距离。G1、G3 查全库，G2、M2 查类内。G1、G2 用全局阈值，G3、M2 用逐类阈值。
- 阈值从验证真类距离估计，类内用 local_true，全库用 all。逐类阈值按真类分组。模拟部署和测试用预测类选择阈值及检索范围，使用 local 或 all。沿用 NumPy 的 higher 分位数，距离等于阈值时接纳。
- 验证预算为 1%、1.5%、2%、2.5%、3%。固定验证 KRR ≥ 95%，FAR 计入正常误拒与误认攻击。每组取 0.9500 至 1.0000（含端点，步长 0.0001）中满足两项约束的最小 q。上界扩至 1 以覆盖严格预算。相同分数不拆分，沿用 E7 的 1e−9 容差。即使 q=1 也可能因分类错误等原因无解。
- 无可行点时 q 留空，只给出两项验证缺口之和最小的候选 val_q 及阈值，并列取较小 q。该组不报告测试表现，涉及它的配对差值留空。
- 相同验证上限不保证相同实际测试 FAR。先看实际 FAR 差，再结合漏放、最低 CAR、KRR 判断代价。五档共享同一批测试记录，不能作为五次独立试验，不能按测试结果重选主预算。

## 输出

- locked/candidates.csv 保存四组共 2,004 个验证候选。locked/choices.json 保存五档共 20 个选点或不可行记录。
- summary/report.md 列出各组实际 FAR、已知保留、最低 CAR、三种 DoS 去向及配对差值。
- summary/metrics.csv 含各类 CAR、绝对计数、AUROC、OSCR。val_ 表示验证集，far、krr 等不带前缀的性能指标为测试值。
- summary/pairs.csv 每档比较 G2−G1、M2−G3、G3−G1、M2−G2、M2−G1，共 25 行。正负号为左减右。_pp 单位为百分点，_delta 为条数，其他比例用 0 至 1 表示。重点检查 M2−G1、M2−G2 的 pass_n_delta 和 false_alarms_delta。
