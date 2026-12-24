# DoS、seed 42 正常放行分支复查

使用固定的 C4＋C5Q2 作为第一阶段。复查只处理第一阶段预测为 Normal 且落在支持域内的记录。比较原 Normal DAE 结构、普通 79 维 AE、Zhou 正反向分组、固定五组和跳过不可用方向包间隔的五组方法。表中也保留第一阶段单独运行的结果。

训练只使用本折正常训练流量。保留 R2D0 的 78 维标准化输入、网络结构和训练配置，在 V1 正常流量上早停。旧权重的早停使用过整个已知验证集，本次按同一配置重训。普通 AE 和分组模型共用正常训练流量拟合的 79 维中位数和 Min-Max 参数。V1 的正常与已知攻击用于选 Zhou 候选组及确定各组的约登阈值与融合权重。按共有特征对重复验证记录分组，再将组分到 V1、V2。跳过版和固定版使用同一套组分数。

V2 内被第一阶段放行的真正常样本用于分别锁定各方法的最终阈值。复查新增误报预算为 0.25%、0.5%、1%。主表优先取 0.5%。如果完整 V2 的正常误拒超过 3% 或已知保留率低于 95%，则检查 0.25% 档。所有阈值确定后在同一批放行测试流量上计数。表中保存实际验证和测试误报。DoS 家族留出，采用历史样本划分。报告中另列验证和放行测试中与正常训练流量的 79 维特征向量重复的数量。

## 运行

在仓库根目录激活之前的虚拟环境。三条输入路径分别指向 G1 的正式划分与预处理器、同次 C4 与 C5Q2 的产物、原始 85 列 CSV。用于本机复核时可换成 `--device cpu`。

先用 `--check-inputs` 检查路径、G1/C4 文件校验值、C5Q2 半径和 CSV 表头。该命令可以省略 `--output`。若服务器没有研究一结果，可以同步已保存的冻结快照。将快照解压到 `data/research_1/dos_seed42/` 后，将下方 `--gpu-root` 改成 `data/research_1/dos_seed42/review_snapshot`。该目录应同时包含 `C4/` 和 `C5Q2/`。

```bash
source .venv/bin/activate
python -u -m experiments.research_2.dos_normal_review.run \
  --gate1-root data/research_1/dos_seed42/G1/formal/dos_seed42 \
  --gpu-root 'outputs/research_1/dos_seed42_a100/GPU版本' \
  --csv-dir data/cicids2017_85/csv \
  --device cuda \
  --output outputs/research_2/dos42_normal_review_a100
```

本机历史第一阶段文件可用 `--gate1-root '../研究内容一/G1/formal/dos_seed42'` 和 `--gpu-root '../研究内容一/GPU版本'`。若 A100 上使用重新训练的 C4，先核对放行数与本机历史快照的差异。短跑检查可加 `--epochs 1 --dae-epochs 1 --max-train-rows 5000` 和新的输出目录。正式运行用默认 10 轮 AE、至多 30 轮 DAE、全部正常训练流量。

| 文件 | 内容 |
|---|---|
| `overall.csv` | 预算、放行分母、找回数和率、新增误报数和率、完整链路各指标 |
| `by_attack_type.csv` | 按子类及 IAT 可用性拆分。固定版和跳过版另报各自独有的告警数 |
| `report.json` | 输入校验值、V1/V2 样本量、训练配置、阈值和模型选择 |
| `models.pt` | 模型权重、预处理参数和组内重构误差参考 |
| `split_manifest.npz` | 源文件和行号编码、V1/V2 归属、逐条验证及测试分数 |
