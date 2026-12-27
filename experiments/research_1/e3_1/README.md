# E3-1 分位数敏感性 · DoS / seed 42

复用 E1 原始 C4 和 E0 的 68 维划分。B1 按真实类别使用全部训练样本估计中心、全部验证样本估计半径。B4 两处仅使用分类正确的样本。每组固定中心，对各类验证距离同时取 0.95、0.96、0.97、0.98、0.99 分位数（higher）。每个分位数在类间共享，半径按类计算。

不训练、不重采样、不启用多约束选点。完整验证集参与评价。先锁定十组边界，再读取测试集，按分类器预测类别判定，距离不超过该类半径即接纳。异常分数为预测类距离减该类半径。全部测试结果仅用于敏感性分析。

## A100 运行

沿用原 .venv 和 CUDA PyTorch。默认读取 data/research_1/e0_85_68d/dos/seed_42 和 outputs/research_1/e1_68d/dos/seed_42/fit/C4 中的 best.pt、complete.json、frozen.json。无需 E2 输出。可通过 --data、--c4、--output 指定其他路径。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e3_1.test_e3_1 -v
  python -u -m experiments.research_1.e3_1 --check
  python -u -m experiments.research_1.e3_1
  cat outputs/research_1/e3_1_q95_99_68d/dos/seed_42/summary/report.md
)
```

预检不读取测试数组、不写结果。中断后重跑同一命令可校验并跳过完整阶段。避免并发写入同一目录。

## 结果

- summary/report.md 分列已知验证集、全量测试、排除与训练集变换后重合的测试子集。q = 0.95 对应 E2 的 B1 和 B4。
- summary/validation.csv 为 10 行已知验证结果。summary/metrics.csv 为两个测试范围共 20 行结果。比例为 0 至 1。
- summary/support.csv 为 60 行逐类半径、中心位移和样本使用情况。summary/classification.csv 保存共用的 C4 闭集指标。
- locked/boundaries.json 记录十组边界。evaluation/*_decisions.npz 按 B1_q95、B4_q99 等前缀保存每组的 distance、radius、score、out。−1 表示拒识。
