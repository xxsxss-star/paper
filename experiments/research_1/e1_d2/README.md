# E1-D2 · 68 维特征能否区分短流 Bot

仅使用 DoS 留出、seed 42 的已知训练集和验证集，比较六分类模型在拒识前的表现。短流定义为正向、反向各 1 个包，不限制时长、字节数或端口。所有已知类别、全部流量都参与训练。分组仅用于统计，不作为新特征或分类规则。程序不读取已知测试、未知测试或补充测试的数组，不拟合拒识半径。

## 在 A100 服务器运行

使用服务器 CPU。无需 CUDA、重新训练 C4 或重新运行 E0。建议先预留约 12 GiB 可用内存和 2 GiB 磁盘，实际需求取决于 scikit-learn 版本、树的大小和并行数。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -r experiments/research_1/e1_d2/requirements.txt
python -m unittest experiments.research_1.e1_d2.test_d2 -v
python -u -m experiments.research_1.e1_d2 --check
```

默认输入为 `data/research_1/e0_85_68d/dos/seed_42/` 和 `outputs/research_1/e1_68d/dos/seed_42/fit/C4/`。可分别通过 `--data` 和 `--c4` 指定其他路径。预检验证 E0、C4 的来源、列序、类别映射和校验值，逐行比对文件编号、原始行号、标签，输出短流样本数。与已有 E1-D1 结果一致时，应看到训练集 C4 命中 0/520、验证集 0/118。预检成功后会显示 `Preflight OK`。

```bash
nohup python -u -m experiments.research_1.e1_d2 --jobs 4 > e1_d2_dos42.log 2>&1 &
tail -f e1_d2_dos42.log
```

按 Ctrl+C 退出日志查看。每种模型依次执行，拟合期间可能较长时间没有新日志。看到 `E1-D2 complete` 后查看报告。

```bash
OUT=outputs/research_1/e1_d2_68d/dos/seed_42
cat "$OUT/summary/report.md"
```

`--jobs` 指定随机森林并行数及梯度提升树 OpenMP 线程上限，默认 4。CPU 或内存紧张时可在首次正式运行前改为 2。使用 `--output` 可指定新目录。中断后重跑相同命令会校验并跳过已保存的模型，未完成的模型从头拟合。输出目录不要并发写入。若环境、代码、并行配置或文件校验不一致，请使用新输出目录。

## 固定的比较方案

| 模型 | 方法 | 主要参数 |
|---|---|---|
| C4 | E1 已选出的联合训练 MLP | 复用 train_features.npz 与 validation_features.npz 中的 pred |
| DT | 决策树 | Gini，叶节点至少 2 条样本 |
| RF | 随机森林 | 100 棵树，分裂候选特征数为特征总数的平方根，叶节点至少 2 条样本 |
| HGB | 直方图梯度提升树 | 学习率 0.05，100 轮，每棵树最多 31 个叶节点，每叶至少 20 条，L2 正则系数 5 |

- 新模型只接收 E0 的 68 维 X，沿用 C4 的训练集有效样本数权重公式，β 为 0.9999，样本按真实类别赋权。随机种子固定为 42。没有额外重采样，RF 内部按标准 bootstrap 建树。
- 树模型的参数预先指定，HGB 关闭内部早停，所有已知训练行均用于拟合。按模型默认的多类预测规则输出类别，不使用验证集调阈值。C4 使用过验证集早停，各方法训练目标不同，因此结果用于诊断特征的可分性，不能单独证明某个训练因素造成了错误。
- 报告关注短流 Bot 的命中、其他 Bot 的保留和 Normal 被误判为 Bot 的代价。全部 Normal → 任意攻击是拒识前的分类误报。总体 Bot 精确率分母包含所有预测为 Bot 的样本。短流组指标只在同一组内计算。分类阶段 Bot 召回率达到 90% 仍不保证 K5 能选出可行半径。

## 产物

| 路径 | 内容 |
|---|---|
| `summary/report.md` | 验证集和训练集对比 |
| `summary/metrics.csv` | 全量、短流、其他、短流目的端口 8080 及非 8080 五组的指标和分母，含相对 C4 挽回和丢失的 Bot 数 |
| `summary/confusion.csv` | 各组混淆矩阵，行表示真实类别，列表示预测类别 |
| `DT/`、`RF/`、`HGB/` | 模型 model.joblib、按 E0 原序保存的逐条预测、真实标签、文件编号和原始行号 |
| 各阶段的 `complete.json` | 文件校验值，模型目录还包含环境版本、类别权重、参数和输入来源 |

缺少分母时 CSV 单元格留空。分组中的短流与其他互斥，两个端口子组是短流的进一步拆分。验证集已用于问题定位，结果属于探索性诊断，不代表独立测试或未知攻击拒识性能。
