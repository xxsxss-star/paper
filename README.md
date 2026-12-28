# 硕士论文实验代码

本仓库用于维护硕士论文的实验代码。GitHub 远端为 [xxsxss-star/paper](https://github.com/xxsxss-star/paper)。

| 目录 | 用途 |
| --- | --- |
| `experiments/research_1/` | 已知流量分类、类自适应支持域及第一阶段拒识实验。 |
| `experiments/research_2/` | 第一阶段正常分支复查，以及直接在 CICIDS2017 全量测试集上的异常评分对照。 |
| `common/` | 两项研究共用的数据读取、预处理、运行环境和评价逻辑。共用后再移入这里。 |
| `configs/` | 按研究内容存放可共享的实验配置。服务器绝对路径放在本地 `*.local.yaml` 或 `*.local.yml` 中。 |
| `tests/` | 实验代码的测试，按对应模块组织。 |

数据集、模型权重和实验生成结果使用本地或服务器目录，分别对应 `data/`、`checkpoints/` 和 `outputs/`。论文、专利、参考文献和历史实验继续由外层论文项目管理。

历史实验脚本和结果保存在外层论文项目的 `研究内容一/`。重跑 C4 和 C5Q2 所需的源码和配置位于 `experiments/research_1/legacy/`。

## 研究一 TrafficLabelling 68 维实验

当前 [E1 固定 95% 分位数评价](experiments/research_1/e1/README.md) 复用 [E0](experiments/research_1/e0/README.md) 的 DoS、seed 42 划分和原始 C1–C4 权重。运行 `python -u -m experiments.research_1.e1.fixed95`，四组统一用 B4，不训练、不增强采样、不按约束选点。

[E2 支持域估计消融](experiments/research_1/e2/README.md) 固定原始 C4 和 95% 分位数，在 DoS、seed 42 上比较 B1–B4。

[E3-1 分位数敏感性](experiments/research_1/e3_1/README.md) 复用原始 C4，对 B1、B4 分别评价 0.95 至 0.99 的五档分位数。

[E3-2 多约束校准](experiments/research_1/e3_2/README.md) 固定 B1，复用 E3-1 的 C4 结果，比较 K1–K4，检查逐类相对保留约束是否改变验证集选点。

[E4 已知类支持域诊断](experiments/research_1/e4/README.md) 只读取 C4 训练和验证特征，比较中心距离、近邻距离与多中心分群稳定性。

[E5 支持域画法对比](experiments/research_1/e5/README.md) 复用原始 C4，比较单中心、每类多中心与 10NN 局部密度三种画法，统一按 K2 规则在验证集选点，并附远样本标签审计。

[E6 冻结边界考试](experiments/research_1/e6/README.md) 不重训练、不调参，把 E5 锁定的 M0/M2 边界应用到从未参与任何环节的 Infiltration 与 Heartbleed 补充测试集上，报告分家族拒识结果。

[E7 置信度基线与近邻两因素对照](experiments/research_1/e7/README.md) 复用 DoS/42 的 C4 和 E5，比较 MSP、全库与类内近邻、全局与逐类阈值，重放 M2 的 K1、K2 校准。

[E7-4 同一验证误报预算下的近邻对照](experiments/research_1/e7_4/README.md) 在 CPU 上复用 E7 距离，按五档验证 FAR 上限比较 G1、G2、G3、M2。

[E8 PortScan / 42](experiments/research_1/e8/README.md) 独立训练 C4，比较七组主实验、五档验证误报预算与 M2 双约束校准。在 A100 仓库根目录运行 `bash experiments/research_1/e8/run_a100.sh`。

[E8-A 距离与阈值诊断](experiments/research_1/e8_a/README.md) 使用已有 E7、E7-4、E8 产物，比较 DoS 和 PortScan 的检索距离变化、双向判决转移与逐类接纳代价。

多种子稳健性用 `experiments/research_1/seeds.py`（`fit` / `e5` / `e6` 三个子命令，仅放宽 E0 划分种子，校验逻辑与哈希链不动）。

### E1 历史诊断（本轮跳过）

已有 E1 的 C4 结果后，可运行 [E1-D2 短流 Bot 诊断](experiments/research_1/e1_d2/README.md)，在相同训练集和验证集上比较 C4 与三种树模型。

[E1-D4 采样策略诊断](experiments/research_1/e1_d4/README.md) 复用 C4 对照，在原 MLP 上比较全部 Bot 过采样、短流 Bot 过采样与每批固定 1 条短流 Bot。

[E1-D5 采样强度敏感性实验](experiments/research_1/e1_d5/README.md) 复用 C4 和 D4 的 S2，比较七种强度及其在已知验证集上的 B4+K5 校准可行性。

[E1-D6 最终拒识评价](experiments/research_1/e1_d6/README.md) 固定 A6，比较采样前后的 DoS 拒识、正常放行与已知类别接纳。

## 在 A100 上重跑研究一历史实验

把 `experiments/research_1/` 和 `data/research_1/dos_seed42/` 同步到服务器代码目录下的对应位置。数据目录包含已有划分的缓存和预处理器，以及 C4 对照报告所需的 C1–C3 指标和权重。它由 Git 忽略，需要单独同步。

从仓库根目录运行。以下命令使用已装有 CUDA 版 PyTorch 的虚拟环境。

```bash
source .venv/bin/activate
python -m pip install -r experiments/research_1/requirements.txt
python -m experiments.research_1.run --check-inputs
python -u -m experiments.research_1.run
```

输入检查会验证八个文件的 SHA256。正式运行会训练 C4，随后使用新权重重新执行 C5Q2 校准和测试。默认结果放在 `outputs/research_1/dos_seed42_a100/`。重新运行时可以用 `--output` 指定一个新目录。

## 研究二输入预检

在已安装 NumPy 的环境中，从本仓库根目录运行，两个参数分别指向数据缓存和 C5Q2 的第一轮判定文件。

```bash
python experiments/research_2/preflight.py \
  --cache '../研究内容一/G1/formal/dos_seed42/cache/dos_seed42_full.npz' \
  --decisions '../研究内容一/GPU版本/C5Q2/formal/dos_seed42/artifacts/gpu_c5q2_decisions.npz'
```

预检核对测试样本 ID 的顺序和已知样本标签，并统计第一轮接纳为 Normal 的测试流量。服务器上用实际文件路径替换命令中的路径。C5Q2 判定文件保存的是测试流量的结果，第二轮校准还需要对验证集运行第一轮分类器和支持域判定。

## 运行研究二的五组对照

在服务器上使用可访问 CUDA 的 PyTorch 环境。原实验使用 PyTorch 2.6。在此环境中安装其余依赖：

```bash
python -m pip install -r experiments/research_2/requirements.txt
```

以下命令使用上一步重跑后的产物。也可把六个输入参数换成已有结果对应的文件路径。

```bash
GPU_ROOT='outputs/research_1/dos_seed42_a100/GPU版本'
GATE1_ROOT='data/research_1/dos_seed42/G1/formal/dos_seed42'
C5Q2_ARTIFACTS="$GPU_ROOT/C5Q2/formal/dos_seed42/artifacts"

python -m experiments.research_2.run \
  --cache "$GATE1_ROOT/cache/dos_seed42_full.npz" \
  --preprocessor "$GATE1_ROOT/artifacts/preprocessor.joblib" \
  --checkpoint "$GPU_ROOT/C4/formal/dos_seed42/artifacts/gpu_c4_state_dict.pt" \
  --decisions "$C5Q2_ARTIFACTS/gpu_c5q2_decisions.npz" \
  --support-domain "$C5Q2_ARTIFACTS/gpu_c5q2_support_domain.npz" \
  --stage-one-metrics "$C5Q2_ARTIFACTS/gpu_c5q2_metrics.json" \
  --output outputs/research_2/dos_seed42_fpr01 \
  --device cuda --epochs 10 --batch-size 2048 --false-positive-budget 0.01
```

快速检查可使用 `--epochs 1 --max-train-rows 2000` 和一个新的输出目录。本地 CPU 检查时使用 `--device cpu`。测试命令为 `python -m unittest discover -s tests`。

| 组别 | 判定方式 |
| --- | --- |
| A | 固定的第一阶段 C5Q2，直接保留原判定。 |
| B | 普通自编码器重构 12 项正反向特征。按方向计算包数与字节数的误差，标准化后取两边的较大值。 |
| C | 只看 6 项正向特征，预测反向包数和字节数。 |
| D | 只看 6 项反向特征，预测正向包数和字节数。 |
| E | 复用 C 和 D，取标准化后两边误差的较大值。 |

复查范围是第一阶段接纳为 Normal 的流量。输入使用按方向列出的特征白名单，全流汇总值和跨方向派生列不参与第二阶段训练。候选模型共同使用真实 Normal 训练样本，特征变换参数也从这些样本拟合。

验证阶段重新执行冻结的第一阶段，从真实 Normal 流量中选出被接纳的样本。随机分成两部分，分别用于标定方向分数的尺度和计算阈值。实验默认在后一部分上给每个方法分配 1% 的新增误报预算，实际误报率受并列分数影响。在锁定全部阈值后才计算留出攻击的复查结果。

输出目录中，`comparison.csv` 汇总各组的新增正常误报、未知攻击找回率、总体未知拒识率和总体攻击告警率。`report.json` 还保存阈值、输入指纹及 C、D 找回样本的重叠情况。`review_models.pt` 保存三套模型和评分参数。总体攻击告警率将第一轮输出已知攻击和输出未知都计为告警，总体未知拒识率统计最终输出未知的比例。

## CICIDS2017 全量测试的四种评分

训练一个共享自编码器，对全部攻击类别和留出的正常测试流量比较全特征 MSE、B_original、B_4、B_12。输出包含逐类别结果和总体二分类结果。[A100 运行命令](experiments/research_2/full_dataset_scoring/README.md)

也可以在相同划分上分别训练 12 项损失模型和 4 项损失模型，验证按评分维度调整训练损失的效果。[两模型对照与 A100 运行命令](experiments/research_2/aligned_training/README.md)

在相同的全量划分上重跑方向遮蔽时，可比较普通自编码器的 MSE 和 B_original、正向预测反向 C、反向预测正向 D 以及双向融合 E。[遮蔽重构对照与 A100 运行命令](experiments/research_2/masked_reconstruction/README.md)
