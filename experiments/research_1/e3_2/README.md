# E3-2 多约束校准 · B1 / 原始 C4 / DoS / seed 42

从 E3-1 的五个 B1 分位数（0.95 至 0.99，步长 0.01）中，按已知验证集选满足全部指定条件的最小 q。无可行点时报告 infeasible，不放宽约束。以下编号仅适用于本轮。

| 组别 | 已知保留率 ≥95% | 正常总误报率 ≤3% | 每个已知攻击类相对保留率 ≥95% |
|---|---|---|---|
| K1 | ✓ | | |
| K2 | ✓ | ✓ | |
| K3 | ✓ | | ✓ |
| K4 | ✓ | ✓ | ✓ |

相对保留率 = 该类正确接纳数 / 拒识前该类分类正确数。五个攻击类逐一判断，Normal 不参与第三项。分母为零时该项未定义，K3、K4 不通过。使用原始计数判断含等号的边界，保留绝对正确接纳率供核对。

程序校验原始 C4 权重与 E3-1 记录的来源。E3-1 在 B4 的 validation_used 字段中记录了同一 C4 拒识前的逐类分类正确数，仅用此计数作分母。所有接纳指标、选点和测试均用 B1。锁定 K1–K4 后才读取 E3-1 测试结果。无需重新推理或训练。

## A100 运行

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e3_2.test_e3_2 -v
  python -m experiments.research_1.e3_2 --check
  python -m experiments.research_1.e3_2
  OUT=outputs/research_1/e3_2_b1_68d/dos/seed_42
  cat "$OUT/summary/report.md"
  cat "$OUT/locked/effect.csv"
)
```

预检只核对权重和已知验证记录。--c4 默认指向 outputs/research_1/e1_68d/dos/seed_42/fit/C4（best.pt 和 complete.json）。--source 默认指向 outputs/research_1/e3_1_q95_99_68d/dos/seed_42（locked/boundaries.json、evaluation/results.json 和两个目录的 complete.json）。--output 可指定新的独立目录。

## 结果

- locked/candidates.csv 给出五个候选的验证指标、各类分母和通过情况。selection.csv 给出可行集合和所选 q。
- locked/effect.csv 比较 K3 与 K1、K4 与 K2。前者只考虑已知保留约束，后者还控制正常误报。若选择相同 q，测试判定相同。已有约束可能已排除第三项未通过的候选。
- summary/metrics.csv 记录所选 q 的全量测试和排除训练重合后的结果。summary/report.md 汇总验证及全量测试。CSV 比例为 0 至 1。该折已用于探索，结果只描述 DoS / 42。
