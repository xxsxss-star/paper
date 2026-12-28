# E7 · DoS / 42 的基线、近邻两因素对照和 M2 校准

复用 E0 的 68 维输入、原 E1 C4 和同次 E5。训练与验证均不筛选预测正确性，保留原始预测，接纳时输出该预测，拒识时输出 −1。不重训，不使用 E6 补充家族。

## A100 运行

沿用原虚拟环境和单张 GPU。预检核对 E0、C4、E5 的元数据、边界与五档候选，重算 C4 验证 Macro-F1。预检不打开测试数组，不运行大规模检索，也不写结果。正式运行会执行精确检索，建议在已有 tmux 会话中运行。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e7.test_e7 -v
  python -u -m experiments.research_1.e7 --check
  python -u -m experiments.research_1.e7
  cat outputs/research_1/e7_68d/dos/seed_42/summary/report.md
)
```

在 data/research_1 和 outputs/research_1 中按 E5 保存的 E0、C4 摘要自动配对，支持 e5_68d 前缀和 *_rerun 目录。多套匹配时优先原版 E5，实际路径打印在终端并写入 locked/complete.json。如需指定一套产物，给预检与正式命令附加相同参数。以下为原版目录示例，重跑版应改成实际路径。

```bash
python -u -m experiments.research_1.e7 \
  --data data/research_1/e0_85_68d/dos/seed_42 \
  --c4 outputs/research_1/e1_68d/dos/seed_42/fit/C4 \
  --e5 outputs/research_1/e5_68d/dos/seed_42 \
  --output outputs/research_1/e7_68d_manual/dos/seed_42
```

保留各阶段 complete.json。中断后用同一版本、环境与参数重跑正式命令，按 locked、evaluation、summary 三个阶段校验并跳过完整阶段，未完成的阶段从头执行。避免并发写同一目录。来源或代码改变时指定新的 --output。若校验失败，应核对产物路径、环境和文件完整性，保留原始记录。

## 实验口径

| 组别 | 分数或检索范围 | 验证阈值 |
|---|---|---|
| AcceptAll | 固定分类器全部接纳，仅作起点 | 无 |
| MSP | 恢复 C4 前向，按双精度 Softmax 计算 1 − 最大概率 | 全局 |
| G1（①） | 合并所有训练嵌入的全库第 10 近邻 | 全局 |
| G2（②） | 类内第 10 近邻 | 全局 |
| G3（③） | 全库第 10 近邻 | 逐类 |
| M2（④） | 类内第 10 近邻 | 逐类 |

- **E7-1** 保留 64 维归一化嵌入。沿用 E5 的分块双精度欧氏距离精确检索。G1 是任务适配的常规近邻基线，在主表只出现一次。
- **E7-2** 估计验证阈值时，G2、M2 查真类库，G1、G3 查合并库。全局阈值合并全部验证距离，逐类阈值按真类分组。模拟部署及测试统一由预测类决定检索和阈值。使用 higher 分位数，等于阈值时接纳。每组按 K2 选 0.95 至 0.99 五档中满足验证 KRR ≥ 95% 且 FAR ≤ 3% 的最小 q。沿用 E5 的 1e−9 容差。无可行点时按 KRR 不足与 FAR 超额之和选最近验证候选，并列取较小 q。主表不报该组测试表现，五档事后对照标明可行性。
- **E7-3** 从 E5 的 summary/candidates.csv 重算 M2 的 K1（仅 KRR）与 K2 可行集合，逐档核对新验证结果和已选半径。所有候选及规则锁定后，重新前向核对 E5 两个测试集的来源、标签、预测、嵌入和训练重合标记。复用校验过的 E5 M2_distance，重放每条 M2 判决和分数。通过后才计算测试全库距离。K1 和 K2 在相同测试距离上使用各自阈值，选点相同时不主张新增约束有效。

## 结果文件

- summary/report.md 汇总主表、配对、五档可行性、K1/K2 和逐类 CAR。
- summary/metrics.csv 包含全部接纳与五个校准方法，提供全量测试分母、三种未知去向、FAR、KRR、正确接纳、逐类 CAR、最低 CAR、AUROC 和 OSCR。排序分数为异常分数减所用阈值，全部接纳无排序分数。
- summary/candidates.csv 为 25 行验证记录。summary/sweep.csv 为 25 行预设分位数测试结果，均不依据测试表现重新选点。
- summary/pairs.csv 的 4 行 K2 选点差和 20 行同 q 差均按左减右计算，_pp 为百分点。G2−G1、M2−G3 检验检索范围，G3−G1、M2−G2 检验阈值策略。放行差为负表示漏放减少，应同时检查 FAR、最低 CAR 与 KRR。
- summary/calibration.csv 为 M2 两条规则的可行集合、选点、验证指标和测试结果。除 _pp 列外，各率均为 0 至 1 的比例。
- locked/boundaries.json、locked/validation.npz 保存校准候选及验证距离。evaluation/*_decisions.npz 保存来源编号、预测、MSP、全库和类内距离、可行选点的判决，可复算任一预设 q。无需上传原始数据或逐样本文件到 GitHub。
