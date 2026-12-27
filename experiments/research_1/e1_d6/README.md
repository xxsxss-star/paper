# E1-D6 · 锁定 A6 后的最终拒识评价

DoS 留出、seed 42、68 维。复用原 C4 和 D4 的 S2（D5 的 A6，每轮抽取短流 Bot 3,525 次）。不训练、不重新选择采样倍数。该折已参与开发，结果不能当作独立外部验证。

| 组 | 训练采样 | 拒识规则 | 用途 |
|---|---|---|---|
| G1 | A0 原始 | B1+K2 | 基准 |
| G2 | A6 | B1+K2 | 与 G1 估计相同规则下更改训练采样的影响 |
| G3 | A0 原始 | B4+K5 | 保留原先无可行解的记录 |
| G4 | A6 | B4+K5 | 评价完整方案 |

B1 用每类全部训练和验证记录估计中心和半径。K2 要求整体保留率 ≥95%、正常误拒率 ≤3%。B4 两处只用分类正确的记录。K5 要求整体保留率 ≥95%、正常总误报率 ≤3%，各攻击类正确接纳率 ≥90%。全部组都按原始已知训练集计算中心，在完整已知验证集上选择最小可行共享分位数。预测类别决定使用哪个半径。没有可行点时不放宽条件，不生成该组拒识测试指标。

## A100 运行

沿用 E1-D5 环境。保留 E0 的 DoS/42 以及 E1 的 fit/C4、D4 的 S2、D5 的 A0 和 A6 目录。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e1_d6.test_d6 -v
python -u -m experiments.research_1.e1_d6 --check
```

预检复算并核对 E1、D5 已有选点和可用边界，使用原保存值。G2 根据 A6 模型单独校准。看到 `Preflight OK` 后正式执行。

```bash
nohup python -u -m experiments.research_1.e1_d6 > e1_d6_dos42.log 2>&1 &
tail -f e1_d6_dos42.log
```

Ctrl+C 退出日志查看。看到 `E1-D6 complete` 后读取报告。

```bash
OUT=outputs/research_1/e1_d6_68d/dos/seed_42
cat "$OUT/summary/report.md"
cat "$OUT/summary/delta_pp.csv"
```

输入目录可用 `--data`、`--c4`、`--s2`、`--d5` 指定，最后一个参数指向含 A0 和 A6 的单折目录。输出用 `--output` 指定。不要并发写入同一目录。重跑会核对输入及校准、跳过完整阶段。若旧输出出现校验冲突，先检查原因再指定新输出目录。

## 结果解读

- 两个模型均冻结后才加载 known_test 和 unknown_test。主表包含全量样本，补充表按各自的 overlap_train_after 排除与训练集变换后重合的记录，沿用相同权重和半径。
- DoS 拒识、误认已知攻击、正常放行三项合计 100%。最后一项是漏报。正常总误报包括误判为攻击和拒为 Unknown。短流命中仅统计测试集双向各 1 包且最终正确接纳的 Bot。
- `summary/metrics.csv` 包含每个已知攻击类的分母和正确接纳率等，`classification.csv` 是拒识前的分类与表征指标。其余 CSV 的比例用 0～1 表示，`delta_pp.csv` 单独用百分点，后组减前组。只有对照双方均选出 q 才报告差值。
- `summary/selection.csv` 和 `candidates.csv` 记录验证集选点与候选。模型与边界位于 `locked/`，逐条预测位于 `evaluation/`，-1 表示 Unknown。
- 重点看 G2−G1 的拒识、放行、误报及 Bot 正确接纳变化。G4 和 G2 同时改变边界估计和校准，差异不能单独归因于 K5。G3 无解时不能计算 G4−G3。
