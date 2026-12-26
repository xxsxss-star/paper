# E1-D5 · 短流 Bot 采样强度敏感性实验

复用 DoS 留出、seed 42 的 68 维输入、E1 的 C4 和 D4 的 S2。只访问已知训练集与验证集。短流指正反方向各 1 包。网络、原训练集类别权重、两次 Dropout 前向、监督对比损失、Adam、批量 512 和验证集 Macro-F1 早停均沿用 C4。

## A100 操作

使用运行 D4 的原环境。在仓库根目录执行以下命令。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
nvidia-smi
OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e1_d5.test_d5 -v
python -u -m experiments.research_1.e1_d5 --check
```

预检校验两组权重和原始逐条预测，打印首轮采样次数，并验证一次 CUDA 前向与反向传播。看到 `Preflight OK` 后启动。

```bash
nohup python -u -m experiments.research_1.e1_d5 > e1_d5_dos42.log 2>&1 &
tail -f e1_d5_dos42.log
```

Ctrl+C 只退出日志查看。程序先校准已有的 A0、A6，再依次训练并校准 A1～A5。每组最多 20 轮，连续 3 轮未改善就停止。日志出现 `E1-D5 complete` 后读取汇总。

```bash
OUT=outputs/research_1/e1_d5_68d/dos/seed_42
cat "$OUT/summary/report.md"
cat "$OUT/summary/sampling_epoch1.csv"
```

默认输入为 `data/research_1/e0_85_68d/dos/seed_42`、`outputs/research_1/e1_68d/dos/seed_42/fit/C4`、`outputs/research_1/e1_d4_68d/dos/seed_42/S2`。如目录不同，用 `--data`、`--c4`、`--s2` 指定。重跑同一命令会校验并跳过完成组，未完成的一组从头运行。不同环境或修改配置后用 `--output` 指定新的结果目录。同一输出目录不要并发运行。

## 采样和校准

| 组 | 倍数，含原始样本 | 每轮短流 Bot 抽取次数 | 模型来源 |
|---|---:|---:|---|
| A0 | 1 | 520 | 原 C4（D4 的 S0） |
| A1 | 2 | 1,040 | 从头训练 |
| A2 | 3 | 1,560 | 从头训练 |
| A3 | 4 | 2,080 | 从头训练 |
| A4 | 5 | 2,600 | 从头训练 |
| A5 | 6 | 3,120 | 从头训练 |
| A6 | 约 6.78 | 3,525 | D4 的 S2 |

沿用 S2 随机混排，增加的抽取次数替换同等数量的 Normal。每轮 1,804,623 条、3,525 步。倍数增加也会降低 Normal 曝光量。所有评估和 B4 类中心估计都回到原始样本顺序，每条记录只计一次。训练和验证只用各自分类正确的样本估计中心和半径，全部验证样本按预测类别检验。

K5 从 0.95 至 0.99 间隔 0.01 取最小可行共享分位数。要求整体已知保留率至少 95%、正常总误报率至多 3%、各已知攻击类正确接纳率至少 90%。无解记录 infeasible，缺少估计样本等情况记录 unavailable，不替换约束。

分类表同时检查 Bot 召回、精确率、正常误报与其他类别表现。校准表仅展示验证集可行性。各组单独选 q，程序不按未知攻击结果挑选采样倍数。验证集参与早停、校准与方案比较，不作为独立测试结果。

汇总目录的 metrics.csv、confusion.csv 记录拒识前分组指标及混淆矩阵，candidates.csv、selection.csv 记录候选与选点。每组保存逐条分类预测、results.json（含可行组的中心与半径）。新训练的五组另存 best.pt、history.csv。
