# E1-D4 · C4 采样策略诊断

本次只使用 DoS 留出、seed 42 的 68 维训练集和验证集。短流指正反方向各 1 个包。短流标记只用于安排训练批次和分组评价。训练与部署输入依然是 68 维，不加源端口，不改变网络、损失或拒识规则。本实验止于已知六分类，不加载任何测试数组。

## 在 A100 上运行

沿用 E1、E1-D2 的虚拟环境和原目录，依赖 CUDA 版 PyTorch、NumPy 和 E1-D2 已安装的 scikit-learn。预检校验 E0、E1 C4 的产物、样本编号和参数，用原权重复算训练和验证预测，核对首轮采样计划，并运行一个 S3 批次的前向和反向传播。预检不保存模型。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
nvidia-smi
OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e1_d4.test_d4 -v
python -u -m experiments.research_1.e1_d4 --check
```

看到 `Preflight OK` 后运行。S0 默认直接复用 `outputs/research_1/e1_68d/dos/seed_42/fit/C4/` 的最佳模型。其余三组从相同随机种子的初始权重开始，依次训练，按原验证集六类 Macro-F1 选择最佳轮次，最多 20 轮，耐心值 3。各组早停轮次可能不同。

```bash
nohup python -u -m experiments.research_1.e1_d4 > e1_d4_dos42.log 2>&1 &
tail -f e1_d4_dos42.log
```

Ctrl+C 退出日志查看后，后台任务继续运行。看到 `E1-D4 complete` 后读取结果。

```bash
OUT=outputs/research_1/e1_d4_68d/dos/seed_42
cat "$OUT/summary/report.md"
cat "$OUT/summary/sampling_epoch1.csv"
```

可用 `--data` 指定 E0 单折目录，`--c4` 指定 E1 的 fit/C4 目录，`--output` 指定新实验目录。不要同时运行两个进程写入相同目录。中断后按原命令重跑，完整且校验通过的方案会跳过，未完成的一组从头开始。若配置、环境版本或输出发生变化，请使用新的输出目录。

## 采样设计

每轮 1,804,623 次抽取，批量 512，最后一批 335 条，共 3,525 次更新。原训练集有 520 条短流 Bot。为保证 S3 每批恰有 1 条，S1 至 S3 每轮统一增加 3,005 次 Bot 抽取，随机替换等量 Normal。三个方案每轮替换相同的 Normal，下一轮重新抽取。所有原始 Bot 每轮至少出现一次。重复抽取在目标池中先打乱再循环，最后一轮循环可能只用到部分样本。类别权重仅按原训练集统计，评估时始终使用未过采样的完整训练集和验证集。

| 组别 | 额外抽取对象 | 每轮 Bot 抽取次数 | 安排方式 |
|---|---|---:|---|
| S0 | 无 | 1,376 | 复用原 E1 C4，首轮统计按原始随机种子重建 |
| S1 | 所有 Bot | 4,381 | 随机混排 |
| S2 | 仅短流 Bot | 4,381 | 与 S1 的类别顺序一致，短流 Bot 共 3,525 次 |
| S3 | 仅短流 Bot | 4,381 | 保持 S2 每条记录的出现次数，仅将同批多出的短流 Bot 与缺少短流 Bot 的批次中的随机样本交换 |

S1 对 S0 检查增加 Bot 总体曝光的作用。S2 对 S1 检查额外抽取是否应集中到短流。S3 对 S2 检查固定每批 1 条的作用。S1 至 S3 相对 S0 都降低了 Normal 的抽取量，需同时关注正常误报。重复抽取不会增加独立样本数。

## 读报告

- `summary/report.md` 汇总短流和其他 Bot 命中数、Bot 召回率、精确率、F1、整体 Macro-F1 及 Normal 的误报。报告中的预测概率为六类 Softmax 输出，未做概率校准。
- `summary/metrics.csv` 和 `summary/confusion.csv` 记录分组指标与混淆矩阵。每组 `*_predictions.npz` 按 E0 顺序记录样本编号、真值、预测、短流标记和 Bot、Normal 的概率。
- `summary/sampling_epoch1.csv` 记录首轮抽取次数和缺少短流 Bot 的批次数。S1 至 S3 的 `history.csv` 保存每轮采样、损失与验证指标，`best.pt` 保存最佳模型。
- 本轮仅作诊断，不能根据它断言 K5 可行或未知拒识率提高。选定改进方案后应重新完成后续校准和独立评价。
