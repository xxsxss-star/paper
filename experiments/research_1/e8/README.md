# E8 · PortScan 留出

[DDoS 留出与双向重放的 A100 运行说明](DDOS.md) · [Brute Force 联合留出与双向重放的 A100 运行说明](BRUTE_FORCE.md)

PortScan 全部 158,930 条留作未知测试，已知类按 E0 映射为 Normal、DoS、DDoS、Brute Force、Web Attack、Bot。Infiltration 与 Heartbleed 单独隔离，不打开 extra_test 数组。使用一张 CUDA GPU 和原实验虚拟环境。seed 42 首批完成后，可用 SEED=17 或 2026 复跑其余划分；SEED 只切换已知集划分，模型训练种子始终为 42。

## A100 启动

```bash
cd /data/zr/paper
git switch main
git pull --ff-only origin main
SEED=17 nohup bash experiments/research_1/e8/run_a100.sh > e8_portscan17.log 2>&1 &
tail -f e8_portscan17.log
```

省略 SEED 即 seed 42。

脚本自动激活 .venv。Ctrl+C 可退出 tail，后台任务继续。也可在 tmux 中前台运行 `bash experiments/research_1/e8/run_a100.sh`。二选一，避免同目录并发写入。默认使用当前可见 GPU 的第一张，按需在启动前设置 CUDA_VISIBLE_DEVICES。

1. 运行小型 CPU 测试。正式实验前，读取已有 DoS/42 的 E7、E7-4 产物，核对完整性及来源。逐条核验原 E7 已选判决，重放 MSP 和四组近邻共 25 个粗网格候选及 20 个预算组合，对比原始计数。校验失败即停止。原档案只用于回归检查。
2. 优先用 data/research_1/e0_85_68d/portscan/seed_$SEED。若缺少该折，脚本先检查 DoS 回归，再用 E0 从 data/cicids2017_85/csv 的 8 个原始 CSV 生成独立的 data/research_1/e0_85_68d_e8/portscan/seed_$SEED，已有完整折时复用。生成新折后正式入口会再次校验 DoS。
3. 校验 E0 类别、种子、来源和标签。按本折训练数据从头训练单个 C4，沿用 E1 的类别平衡交叉熵、监督对比损失、训练种子 42、最大 20 轮、验证 Macro-F1 选点及耐心值 3。历史表的分类召回率按实际输出编号写入本折类别名。
4. 在新训练库上构建单中心和精确第 10 近邻距离，保留全部训练与验证样本。局部距离估计阈值时查验证真类库，模拟部署和测试时查预测类库。全库检索取合并库的第 10 小距离。所有选点在验证阶段锁定，之后才打开本折已知和未知测试数组。相同分类器预测下允许接纳或拒识，不重新分配预测类。
5. 若中断，重新执行启动脚本。fit/C4、locked、known_test、unknown_test、evaluation、summary 逐阶段校验，未完成阶段从头执行，训练不支持从中间轮次恢复。若代码、输入、配置发生变化，保留旧结果并指定新输出目录。

## 目录与可选命令

若实际路径不同，在运行脚本前用 export 设置相应环境变量。PORT_DATA 指向已生成的折目录，CSV_DIR 用于生成新折。

| 变量 | 默认路径 |
|---|---|
| SEED | 42（可选 17、2026） |
| DOS_E7 | outputs/research_1/e7_68d/dos/seed_42 |
| DOS_BUDGETS | outputs/research_1/e7_4_68d/dos/seed_42 |
| E8_OUT | outputs/research_1/e8_68d/portscan/seed_$SEED |
| CSV_DIR | data/cicids2017_85/csv |

E7 与 E7-4 需保留 locked、evaluation 和相应 complete.json。若 E0 折已经存在，也可以直接使用 Python 入口。以下命令用于单独检查，启动脚本已包含正式流程。

```bash
source .venv/bin/activate
python -u -m experiments.research_1.e8 --regression-only
python -u -m experiments.research_1.e8 --check --seed 17 --data data/research_1/e0_85_68d/portscan/seed_17
```

--check 在 DoS 回归后核验本折训练、验证数据，不打开 PortScan 测试数组。--fit-only 在训练 C4 后结束。普通运行去掉模式参数即可。--seed 只能取 42、17、2026，需与 --data 折的划分种子一致。Python 入口使用 --dos-e7、--dos-budgets、--data、--output 指定目录。

## 比较与输出

```bash
OUT=outputs/research_1/e8_68d/portscan/seed_17
cat "$OUT/summary/report.md"
```

- 主实验含 AcceptAll 参照与 M0、MSP、G1、G2、G3、M2。原始五档 q 为 0.95 至 0.99，步长 0.01。K2 选择满足验证 KRR ≥ 95%、正常 FAR ≤ 3% 的最小 q。
- 预算对照固定 KRR 下限，四组近邻按 1%、1.5%、2%、2.5%、3% 验证 FAR 上限选点。q 从 0.9500 至 1.0000，步长 0.0001。25 组同预算配对按左减右计算，放行转拒识、拒识转放行按右侧方法到左侧方法计数。先看 M2−G1 的实际 FAR 和漏放，再看 G2−G1 与 M2−G3 的检索收益、G3−G1 与 M2−G2 的逐类代价。
- M2 校准对照用原网格比较 K1（仅 KRR）与 K2。无可行点时按两项缺口之和最小、并列 q 最小展示验证结果，不给测试分数。相同验证上限不保证测试误报相同。五档共享样本，按单折解释。
- locked 下保留全部验证候选和 boundaries.json。各测试阶段保存本折距离。evaluation 下保存来源编号、逐样本判决和 results.json。summary 下包含 metrics.csv、pairs.csv、budgets.csv、budget_pairs.csv、calibration.csv、report.md。若排除变换后训练重合记录仍有可评价样本，另给 no_train_overlap.csv。_pp 是百分点，_delta 是数量差，其他比例取 0 至 1。
