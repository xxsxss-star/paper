# 研究内容一 · 补充分析 A 和 B

只读取冻结产物，不读取模型权重，不训练、不调参、不重新推理。使用原仓库的 Python 3.10+ 和 NumPy，无需 CUDA。代码依赖仓库内 common.checksums、e1.metrics、e1.storage。

## 在 A100 服务器运行

在服务器的原实验仓库拉取 main 分支，使用现有虚拟环境运行。

```bash
cd /data/zr/paper
git switch main
git pull --ff-only origin main
source .venv/bin/activate
python -m unittest experiments.research_1.supplement_ab.test_ab -v
python -u -m experiments.research_1.supplement_ab
```

终端打印简报，最后一行是结果目录。默认每次新建 outputs/research_1/supplement_ab/时间戳/。可用 --output 指定尚不存在的目录，用 --root 指定包含 data 和 outputs 的项目根目录。退出码 2 表示有缺项或核验异常，查看 report.md 末尾。保留可核验的部分，缺失值不计作零。测试在临时目录生成模拟数据，不能代替正式运行。

## 产物与检查

- A_added.csv 按真实 DoS 和 Normal 分组。先限定 B1_q97_out 为 −1，再看 B1_q98_out 为 0 或正数，分别标为 pass、attack。后续三种判决和比例均来自 M2，以该行 n 为分母。正常重新误报为拒识与误认攻击之和。
- A_transitions.csv 按真实类别和 M0 判决分行，M2 判决分列。reject、pass、attack 依次为拒识、正常放行、误认已知攻击。比例以行合计为分母，零分母留空。报告核对双向转移与净减少放行。
- B_subtypes.csv 包括四个 DoS 子型、合并、排除 Hulk、等权平均。等权平均仅报告比例。合并计数与 E5 全量行复核。
- B_seeds.csv 每次划分每个方法一行。val 和 test 分别为验证与测试，far 是正常总误报，krr 是所有已知样本中未拒识的比例，correct_accept 是正确接纳比例。min_car 和 limiting_class 是全量测试已知攻击最低 CAR 和对应类。E5 的 validation.csv 未保存验证最低 CAR。DoS 计数由全精度比例乘分母恢复并核验整数。Infiltration、Heartbleed、combined 三组分别以 36、11、47 条为分母。三次划分不合并。
- sources.json 记录实际选中的输入目录。CSV 比例取值 0 至 1。

## 输入定位与排查

在 data/research_1 下找 E0 的 split_manifest.json，按 DoS、68 维、实际划分种子和 complete.json 校验。种子 42 还需 label_mapping.json 和 unknown_test.npz。在 outputs/research_1 下查找目录名前缀 e3_1_q95_99_68d、e5_68d 和 e6_extra_68d，包含带 _rerun 后缀的目录。请保留原目录层次和各阶段 complete.json。

A 在 seed_42 下找同一 E0、同一 C4 的 E3-1 和 E5，优先原版。原 E0 被清理时，仍可通过两个 locked 阶段保存的相同 E0、C4 摘要和原路径配对。两边都需 evaluation 下的 known_test_decisions.npz、unknown_test_decisions.npz。按 file_id 和 source_row 排序核对唯一性、标签、预测和锚点。

B 按 E0 摘要找 E5，优先选择有对应 E6 的组合。E6 必须指向该 E5 的 locked 和 evaluation 摘要。B 使用 E5 的 summary/metrics.csv 和 summary/validation.csv、E6 的 summary/destinations.csv，以及 42 的 E5 逐条未知判决。若 A、B 使用不同 E5 版本，另核对 DoS 逐条判决。不要直接拼接不同版本的文件或修改 complete.json。

若缺项，先检查实际文件位置和版本。

```bash
find data/research_1 outputs/research_1 -type f \( -name split_manifest.json -o -name unknown_test_decisions.npz -o -name destinations.csv -o -name validation.csv \) | sort
```

若原版 E3-1 无法与重跑 E5 配对，确认重跑版 E0、C4 的路径，按 experiments/research_1/e3_1/README.md 使用对应 --data、--c4 和独立 --output（例如 outputs/research_1/e3_1_q95_99_68d_rerun/dos/seed_42）重做五档评价后再统计。只有该补算步骤需要 GPU。
