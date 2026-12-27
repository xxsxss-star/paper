# E1 · DoS 留出，seed 42，68 维

## 当前实验 · 原始 C1–C4 + B4，固定 q = 0.95

本轮只运行 `experiments.research_1.e1.fixed95`。使用原始 Bot 数据和原始四组最佳权重，C1 为 CE，C2 为 CB-CE，C3 为 CE + SupCon，C4 为 CB-CE + SupCon。跳过采样实验和多约束校准。该折已用于前期方案比较，结果只描述 DoS / 42。

### A100 上拉取、检查和运行

沿用原 E1 的 Git 工作区和 CUDA 版 PyTorch、NumPy 环境。下列 Bash 命令按顺序执行，任一步失败就停止。可在已有的 tmux 会话内运行。

```bash
(
  set -e
  cd /data/zr/paper
  git remote get-url origin
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  nvidia-smi
  df -h .
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e1.test_fixed95 -v
  DATA=data/research_1/e0_85_68d/dos/seed_42
  FIT=outputs/research_1/e1_68d/dos/seed_42/fit
  OUT=outputs/research_1/e1_b4_q95_68d/dos/seed_42
  python -u -m experiments.research_1.e1.fixed95 --data "$DATA" --fit "$FIT" --output "$OUT" --check
  python -u -m experiments.research_1.e1.fixed95 --data "$DATA" --fit "$FIT" --output "$OUT"
  cat "$OUT/summary/report.md"
)
```

`--fit` 指向原 E1 的 fit 目录。每组需要 `C1/` 至 `C4/` 中各自的 `complete.json`、`best.pt`、`frozen.json`。旧冻结文件仅用于读取最佳轮次和验证分类记录。权重或元数据缺失时从原 E1 备份恢复，程序不会启动训练。无需 D4、D5、D6 的文件。

`--check` 校验 E0、模型来源、参数与文件哈希，加载权重，核对验证 Macro-F1 并试算 B4。不读取测试数组，不写结果。正式执行先保存四组边界，然后读取测试集。某类缺少分类正确的训练或验证样本时，该组记录 `unavailable` 和原因，保留闭集与表征指标，不改用全类估计。重跑同一命令会校验并跳过完整阶段。更换输入或环境后请另选空的 `--output`，同一目录避免并发写入。

### 固定边界和指标

每个模型独立推理。按真实类别分组，仅使用分类正确的训练样本，取 L2 归一化特征的均值再归一化作为中心。用同类分类正确的验证样本到该中心的欧氏距离取 95% 分位数（NumPy `higher`）。全部验证样本参与指标统计，结果不影响半径。测试时按分类头的最高得分类别选择中心和半径，距离小于或等于半径就接纳，否则输出 Unknown。

连续异常分数为到预测类中心的距离减去该类半径，越大越异常。AUROC 以未知为正类。OSCR 为已知正确接纳率对未知误接纳率的曲线面积，分母保留全部已知样本，只有分类正确的已知样本贡献面积。两项面积都对并列分数计半分，均不用于选点。

### 查看结果

```bash
cd /data/zr/paper
OUT=outputs/research_1/e1_b4_q95_68d/dos/seed_42
cat "$OUT/summary/report.md"
cat "$OUT/summary/classification.csv"
cat "$OUT/summary/metrics.csv"
cat "$OUT/summary/validation.csv"
```

| 文件 | 读法 |
|---|---|
| `summary/report.md` | 四组全量对照及排除训练重合后的拒识结果。比例均为 0 至 1。 |
| `summary/classification.csv` | 准确率、Macro-F1、六类召回、各类及宏平均类内距离、平均类间距离和分离比。描述性中心只用于统计当前已知测试子集。 |
| `summary/metrics.csv` | 已知保留、整体和六类正确接纳、正常误拒及误报为攻击、正常总误报、已知攻击正常放行、DoS 三种去向、AUROC 和 OSCR。 |
| `summary/validation.csv`、`locked/boundaries.json` | 每类用于估计的样本数和总数、半径、验证指标。JSON 还保存中心。 |
| `evaluation/C*/*_decisions.npz` | 逐条样本标识、重合标记、真值、特征和预测。可用边界另存距离、半径、分数和最终输出，−1 表示 Unknown。 |

主结果取 `subset=all`。补充行 `no_train_overlap` 在已知和未知测试中分别排除 `overlap_train_after` 为真的记录，沿用全量测试的边界。

---

## 历史 E1 训练和多约束校准（本轮跳过）

以下保留原[实验设计](../e0/研究内容一实验设计_共享分位数多约束校准.md)的训练和选点流程。旧入口会从头训练缺失的模型。

### 历史 A100 运行步骤

使用装有 NumPy 和 CUDA 版 PyTorch 的 Python 环境。沿用 E0 的 NumPy，建议使用项目原有的 CUDA 版 PyTorch 2.6 或兼容版本。若 `import torch` 失败或 CUDA 不可用，先核对激活的环境和服务器驱动。无需安装旧实验的全部依赖。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
nvidia-smi
df -h .
OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e1.test_e1 -v
python -u -m experiments.research_1.e1 --check
```

`--check` 校验 E0 元数据、训练集和验证集的 SHA256、样本数量、标签和输入维度，并在 GPU 上执行一次 C4 前向与反向传播。看到 `Preflight OK` 后再启动正式实验。测试集按使用阶段校验。预检不保存权重。

```bash
nohup python -u -m experiments.research_1.e1 > e1_dos42.log 2>&1 &
tail -f e1_dos42.log
```

按 Ctrl+C 可退出日志查看，后台程序继续运行。看到 `E1 complete` 后查看汇总。

```bash
OUT=outputs/research_1/e1_68d/dos/seed_42
cat "$OUT/summary/report.md"
```

- 如需分段执行，先运行 `python -u -m experiments.research_1.e1 --fit-only`，只训练并校准四组，不读取测试数组。之后去掉该选项运行，会校验并复用已经冻结的模型。
- 可用 `--data` 指定 E0 单折目录，`--output` 指定独立结果目录。预留约 5 GiB 磁盘空间。避免两个进程同时使用同一个输出目录。程序使用当前可见的第一块 GPU。
- 训练和评价以每个模型为单位保存。中断后重跑同一条命令，已完成且校验通过的阶段会跳过，未完成的模型从头训练。若输入、程序、运行环境或文件校验信息不一致，使用新的输出目录。不要直接修改已完成目录中的文件。
- 不要运行上层 `experiments.research_1.run` 来启动 E1，该入口加载历史实验。

### 历史训练配置

| 模型 | 分类项 | 监督对比项 |
|---|---|---|
| C1 | 普通交叉熵 | 无 |
| C2 | 类别均衡交叉熵 | 无 |
| C3 | 普通交叉熵 | 0.1 × SupCon |
| C4 | 类别均衡交叉熵 | 0.1 × SupCon |

四组固定初始化种子与每轮洗牌序列，均使用同一批输入的两次独立 Dropout 前向，分类损失取两次平均。这样可以控制前向次数和批归一化更新次数。C3、C4 用两次前向产生的 64 维特征计算 SupCon，温度为 0.07。同类样本及自身另一视图均为正样本，排除自身同一视图。C2、C4 按完整训练集的类别计数计算有效样本数权重，β 为 0.9999。不重采样。

网络为 68 → 256 → 128 → 64 → 6，前两层后使用 BN、ReLU、Dropout 0.2。Adam 学习率 0.001，权重衰减 0.0001，批量 512，最多 20 轮。每轮用完整已知验证集的分类 Macro-F1 选模型，连续 3 轮无提升则停止，同分保留较早轮次。采用 FP32 并启用 PyTorch 确定性算法。不同软硬件环境仍可能有数值差异。

### 历史校准和测试

使用最佳权重推理，关闭 Dropout。特征先 L2 归一化，各类训练特征的均值再归一化为中心。候选半径为本类验证样本到本类中心的欧氏距离分位数，使用 NumPy 的 `higher`。各类共用一个 q，从 0.95 至 0.99 每隔 0.01 取值。检验时对全部已知验证样本按预测类别取中心和半径，距离等于半径时接纳。

| 规则 | 估计中心和半径的样本 | 选择最小可行 q 的条件 |
|---|---|---|
| B4+K5 主比较 | 各类中分类正确的训练和验证样本 | 整体保留率 ≥95%，正常总误报率 ≤3%，每个已知攻击类正确接纳率 ≥90% |
| B1+K2 共同对照 | 各类的全部训练和验证样本 | 整体保留率 ≥95%，正常误拒率 ≤3% |

所有模型都运行这两套规则。若没有可行点，记录 `infeasible` 和最大 q 下仍然违反的条件。若无法估计中心或半径，记录 `unavailable`。该规则的测试指标留空，不切换方法、不放宽约束。验证通过也不保证测试时仍达标。

四组完成校准并保存后才加载已知测试集和 DoS 测试集。正常总误报统计正常样本被判为任意攻击或 Unknown 的比例。DoS 最终去向分为拒识、被认作已知攻击、被放行为正常。主表保留全部样本，补充表只排除 `overlap_train_after` 为真的样本，沿用相同权重及半径。E1 不使用 extra_test。

### 历史结果文件

| 相对路径 | 内容 |
|---|---|
| `summary/report.md` | 四组分类与拒识对照、不可行原因 |
| `summary/classification.csv` | 最佳轮次、验证 Macro-F1、已知测试分类指标与逐类召回、表征统计 |
| `summary/metrics.csv` | 两种规则的 q、各类分母和正确接纳率、已知保留、误报与 DoS 三种去向 |
| `fit/C*/history.csv`、`best.pt` | 每轮损失与验证分类结果、最佳模型参数 |
| `fit/C*/train_features.npz`、`validation_features.npz` | 按 E0 顺序保存归一化特征 z、真实类别 y、预测类别 pred、file_id 和 source_row，供后续复用 |
| `fit/C*/candidates.csv`、`selection.csv`、`frozen.json` | 候选半径和约束差距、选点与样本计数、冻结的中心和半径 |
| `evaluation/C*/*_decisions.npz` | 测试特征、样本标识、重合标记、各可用规则的预测类距离和最终输出，−1 表示 Unknown |
| 各阶段的 `complete.json` | 校验信息，训练目录同时记录输入与程序版本及配置 |

类内距离为各类平均距离的宏平均，分离比为各类中心两两距离均值除以类内距离。表征统计仅描述当前已知测试子集，使用该子集真实类别计算的描述性中心不会进入分类、半径估计或拒识决策。
