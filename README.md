# 硕士论文实验代码

本仓库用于维护硕士论文的实验代码。GitHub 远端为 [xxsxss-star/paper](https://github.com/xxsxss-star/paper)。

| 目录 | 用途 |
| --- | --- |
| `experiments/research_1/` | 已知流量分类、类自适应支持域及第一阶段拒识实验。 |
| `experiments/research_2/` | 第一阶段判为正常的流量复查，包括普通重构、单向遮蔽预测和双向复查实验。 |
| `common/` | 两项研究共用的数据读取、预处理、运行环境和评价逻辑。共用后再移入这里。 |
| `configs/` | 按研究内容存放可共享的实验配置。服务器绝对路径放在本地 `*.local.yaml` 或 `*.local.yml` 中。 |
| `tests/` | 实验代码的测试，按对应模块组织。 |

数据集、模型权重和实验生成结果使用本地或服务器目录，分别对应 `data/`、`checkpoints/` 和 `outputs/`。论文、专利、参考文献和历史实验继续由外层论文项目管理。

已有实验脚本和结果保存在外层论文项目的 `研究内容一/`。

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

下面是本地目录布局的命令。服务器上可处理目录结构相同的副本，也可以把六个输入参数换成实际文件路径。仓库中只包含代码，输入文件来自已有实验。

```bash
GPU_ROOT='../研究内容一/GPU版本'
GATE1_ROOT='../研究内容一/G1/formal/dos_seed42'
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
