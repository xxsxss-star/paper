# E6 冻结边界考试 · Infiltration / Heartbleed · DoS / seed 42

E5 结论的方法学检验：把冻结的 M0（单中心基线）与 M2（10NN 局部密度）边界原封不动地应用到**从未使用过**的未知家族上。复用原始 C4 权重，无重训练、无重新校准。

## 数据来源

E0 在每个折导出 `extra_test.npz`：Infiltration 36 条、Heartbleed 11 条。该集合不参与任何已知划分、训练、验证、校准或此前的任何评价（E1–E5 从未读取）。E6 按折内校验和读取，并逐行核对家族标签与 `split_manifest.json` 一致。

## 流程

1. 恢复原始 C4 权重与 E5 `locked/boundaries.json`（先校验 E5 产物哈希，被改动即拒绝）。
2. 仅用已知训练/验证数据重建 M0、M2 边界，要求与 E5 锁定值逐值一致（半径差 < 1e-12、q 相同），否则中止——保证考试期间没有任何参数被重新调整。
3. 校验通过后才读取 `extra_test`，套用冻结边界，按预测类别判定（分数 ≤ 0 接纳）。
4. 按家族（Infiltration、Heartbleed、合并）报告：拒识数/率、正常放行、误认攻击、AUROC/OSCR（分母为全部已知测试样本×该家族样本的配对，口径与 E1–E5 相同）。

## A100 运行

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e6.test_e6 -v
  python -u -m experiments.research_1.e6 --check
  python -u -m experiments.research_1.e6
  OUT=outputs/research_1/e6_extra_68d/dos/seed_42
  cat "$OUT/summary/report.md"
)
```

前置：E5 已完整运行（需要 `outputs/research_1/e5_68d/dos/seed_42` 的 locked 与 evaluation 阶段）。--check 只读训练/验证并重放校准，不打开 extra_test。预计几分钟（含两次全量 kNN 校准重建）。

## 结果

- summary/report.md：分方法 × 家族的考试表与判决去向；DoS 参照见 E5。
- summary/metrics.csv、destinations.csv：机器可读明细。
- evaluation/extra_test_decisions.npz：每条样本的 {M0,M2}_distance/_radius/_score/_out 与家族标签、source_row，可回溯原始 CSV 行。

**注意**：Infiltration 36 条、Heartbleed 11 条，比例为方向性证据（1 条 ≈ 2.8%/9.1%），结论请结合拒识数阅读；两个家族均未参与任何设计决策，符合"未知只用于考后评价"的原则。
