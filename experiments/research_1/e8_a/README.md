# E8-A · DoS 与 PortScan 的近邻距离和阈值诊断

[Brute Force 联合留出与双向重放的 A100 运行说明](../e8/BRUTE_FORCE.md)

事后分析，固定两个 seed 42 任务的分类器、样本、距离与阈值。只用 CPU 和 NumPy。沿用原仓库环境，无需训练、恢复权重、重新检索或读取 CSV 原始数据。

## A100 运行

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  python -u -m experiments.research_1.e8_a
  cat outputs/research_1/e8_a_68d/seed_42/report.md
)
```

可选 --check 只核验和计算，不写文件。正式运行已包含所有检查。可用 OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e8_a.test_e8_a -v 在临时目录执行小型测试，测试调用旧实验模块，依赖原环境的 PyTorch、pandas 和 scikit-learn。

| 参数 | 默认目录 | 所需内容 |
|---|---|---|
| --e7 | outputs/research_1/e7_68d/dos/seed_42 | locked、evaluation |
| --e7-4 | outputs/research_1/e7_4_68d/dos/seed_42 | locked、evaluation |
| --e8 | outputs/research_1/e8_68d/portscan/seed_42 | fit/C4/complete.json、locked、known_test、unknown_test、evaluation |
| --output | outputs/research_1/e8_a_68d/seed_42 | 独立输出，已有结果须通过阶段校验 |

保留阶段 complete.json 及原 NPZ 和 JSON。核验校验和、阶段依赖、分母、类别映射、来源编号唯一性和集合隔离。在每一折内部重放原 K2 与五档验证预算下的 G1、G2、G3、M2。E7 主表和 E8 检查逐条判决。E7-4 未另存逐条输出，使用已锁定的阈值和 E7 距离重放，核对计数及逐类结果。不可行设置跳过并单列。切换输入或修改代码时指定新 --output。

## 如何解释

全库距离为 a，预测类内距离为 b。两者均为归一化嵌入到第 10 近邻的欧氏距离。报表同时给出精确相等比例、平方距离差绝对值不超过 1e−12 的比例和增量 b−a 的分布。平方距离容差仅供描述近零数值舍入，所有判决严格使用原始距离 ≤ 阈值。理论上 b ≥ a，反向超差会在报告中提示。距离相等不能证明前十名邻居的类别完全相同，现有档案没有邻居 ID。

以 G2−G1 为例，只取原预测为 Normal 的样本。对每个样本，用 G1 的阈值 t0 和 G2 的阈值 t1 交叉重放。下表各项统计满足条件的条数。

| 距离 | 原阈值 t0 | 新阈值 t1 |
|---|---|---|
| a | A 原放行 | C 仅换阈值 |
| b | B 仅换距离 | D 最终放行 |

先换距离时，两步差为 B−A 和 D−B。先换阈值时，两步差为 C−A 和 D−C。两条路径都应还原 D−A，即拒识转放行数减放行转拒识数。中间组合只用于机制诊断，未单独校准。先后顺序会影响拆分结果。真实正常流量的放行净变化与误报净变化符号相反。五档预算复用相同测试样本，跨家族比较按各自分母解释。

## 输出

- report.md 汇总距离分布、双向转移、距离与阈值分解、已知攻击误放和各类接纳变化。
- distances.csv 含全部未知、预测为正常的未知、已知和各真类子集。close_rate 包含精确相等。空组比例留空。
- transitions.csv 含五种配对、六个设置及三类样本。base_pass、score_only_pass、threshold_only_pass、target_pass 分别为 A、B、C、D。
- changed.csv 记录 G2−G1、M2−G3 双向变化样本的距离增量分布。crossed_base 表示全库通过原阈值、换成类内距离后超出原阈值的条数。
- attack_by_class.csv 给出主表中各真实已知攻击被预测为正常的数量、距离变化与四组实际漏放数。
- thresholds.csv 保存各阈值、q、正确接纳数与 CAR。class_effects.csv 比较 G3−G1、M2−G2。_pp 为百分点，其余比例用 0 至 1 表示。
- sources.json 记录路径、阶段摘要和代码版本。若存在不可行设置，另有 unavailable.csv。

## PortScan 三次划分与跨划分诊断

使用独立入口，同时重放 42、17、2026。只需现有 E8 环境中的 NumPy 和 SciPy，使用 CPU 和主机内存。无需 E7、旧 E8-A 输出、原始 CSV、模型推理或 GPU。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
OMP_NUM_THREADS=1 python -u -m experiments.research_1.e8_a.cross
cat outputs/research_1/e8_a_68d/portscan_cross/report.md
```

- 读取 `outputs/research_1/e8_68d/portscan/seed_{42,17,2026}` 的 fit/C4/complete.json、locked（含 validation.npz）、known_test、unknown_test、evaluation。使用 `--e8-root` 可改 portscan 父目录。
- 按每个 C4 记录的 E0 校验值，自动匹配 `data/research_1/{e0_85_68d,e0_85_68d_e8}/portscan/seed_*`。需要 complete.json、split_manifest.json、train.npz、unknown_test.npz。自定义目录可重复传 `--data-root /path/to/portscan`，替代默认搜索路径。
- `--workers 4` 控制 CPU 近重复查询线程数。三次依次建树，建议预留 8 GiB 以上主机内存。只在本折 E0 变换后的 68 维特征上查训练库最近样本。完全重复取最大坐标差为 0，近重复取大于 0 且不超过 `--epsilon 0.0001`，属于探索性定义。原始重合另用 E0 清洗后的分组核验。各类重合均不从主表剔除。
- 默认写到独立的 portscan_cross 目录。修改参数或代码后用 `--output` 另指定空缺路径。旧 seed_42 报告可直接保留。原入口因归档读取代码版本变化，若需重跑请另指定输出。`--check` 会执行包括建树在内的完整计算但不写结果，无需先跑。
- 小型回归测试用 `OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e8_a.test_cross experiments.research_1.e8_a.test_e8_a -v`，需要 E8 训练依赖。

### 判读顺序

1. report.md 和 operating.csv 对照 M2 的 K1、原 K2、五档实际测试 FAR 和三种去向。原六类 E8-A 明细表增加 seed 列。transitions.csv 的两种顺序使用同一模型内部的距离和阈值。
2. 先用文件清单、file_id、source_row、未知标签和清洗特征分组对齐。matrix.csv 给出 42→2026 和 17→2026 的 M2 转移矩阵，原划分为行。all 为全量，prediction_changed 和 prediction_same 按原始预测类别是否改变拆分，common_normal 为三次均预测正常的交集。shifts.csv 比较主工作点下交集的经验分位变化。lost 为拒识转放行，recovered 为放行转拒识。
3. cdf.svg 左侧为全范围，右侧放大 95% 至 100%。cdf.csv 和 bands.csv 用本折真 Normal 验证距离 local_true 作为参考，经验分位为不大于待测距离的比例，包含并列值。各组仅统计预测 Normal 的记录。K1、K2 和预算线按实际半径映射，重合时以表为准。区间数按原距离判定，首行从最小值起。不要用分位替代原始判决或跨模型移植半径。
4. overlap.csv 与 by_overlap.csv 分别按训练重合状态统计主表去向与跨划分转移。concentration.csv 统计重复特征组贡献，sources.csv 按文件和原始万行段统计。matched.npz 保存逐条来源、预测、主表判决、重合标记、分位及距离减阈值的差，非 Normal 预测的距离相关列为空值。inputs.json 记录来源和版本。

上述检查描述同一批攻击在三次已知集划分中的变化。若需分离训练随机性，另行固定划分重训。
