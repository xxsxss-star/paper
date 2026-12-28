# E9 · 已知攻击漏放诊断

用原 E8 的九折归档复核 M0 与 M2 的漏放差异。按 PortScan、Brute Force、DDoS 和划分 42、17、2026 逐折运行。DoS 开发折不在本次分析内。使用原 .venv，正式分析仅用 CPU，不训练模型、不开启新数据划分、不更改 E0/E8 文件。

## 服务器运行

```bash
cd /data/zr/paper
git switch main
git pull --ff-only origin main
nohup bash experiments/research_1/e9/run_a100.sh > e9.log 2>&1 &
tail -f e9.log
```

看到 E9 complete 后查看汇总。退出 tail 不会终止后台任务。

```bash
cat outputs/research_1/e9_68d/summary/report.md
```

脚本先用临时合成数据跑单元测试，再依次核验真实归档。每折从 outputs/research_1/e8_68d 下读取 fit/C4 的完成标记、locked、known_test、unknown_test、evaluation。按 C4 保存的 E0 指纹匹配 data/research_1/e0_85_68d 或 e0_85_68d_e8 对应家族和划分，核对训练集、已知测试集和清单。近重复查询逐折建树，建议预留至少 8 GiB 主机内存。

- 自定义路径使用 --e8-root 和可重复的 --data-root，均指向包含 portscan、brute_force 和 ddos 的父目录。--workers 默认 2。--output 指定独立的新输出目录。
- 单折示例为 bash experiments/research_1/e9/run_a100.sh --family ddos --seed 42。单折汇总位于 summary_ddos_42，已完成折可在全量任务中复用。
- 缺少原 E0 时可加 --scores-only。该模式保留 E8 的变换后精确重合标记，跳过原始重合和近重复查询，默认写入 outputs/research_1/e9_scores_68d。
- 同版本中断后可重跑原命令。已完成折校验输出清单和运行标识后跳过。输入、版本、模式不同或需要重新核查归档内容时改用新的 --output。不要并发写同一路径。

## 口径与文件

1. 先用已知验证集复算主表和四种近邻的五档选点。M0 使用相同的 501 个 q（0.9500 至 1.0000），在真类中心距离上用 higher 分位数，预测类半径用于判决，等于阈值时接纳。保留率至少 95%，验证 FAR 上限依次为 1%、1.5%、2%、2.5%、3%。选最小可行 q。无解时记录最近候选和缺口，不展示其测试表现。原 K2 和细网格 3% 档分别报告。各折 m0_candidates.csv 和 choices.json 记录验证候选和选点。
2. 核对 E8 判决和测试计数。summary/metrics.csv 包含 M0、G1、G2、G3、M2 的验证与测试指标。每折六种设置，九折共 270 行，含不可行项。相同验证预算不保证相同测试 FAR，应并列看实际误报、KRR、已知及未知漏放。
3. summary/pairs.csv 逐类报告四种去向。ALL 仅汇总真实已知攻击。m2_only 是新增漏放，m0_only 是找回，净差为前者减后者。both_alert 含识别成攻击和拒识。rate 分母为真实类别总数，conditional 分母为该类原预测正常数，分母为零时留空。主表净差的历史核对值按 42、17、2026 顺序为 PortScan +100/+105/+88，Brute Force +95/+98/+113，DDoS +74/+103/+101。历史值仅供复核，不用于选点。
4. 各折 samples.csv 仅列原预测正常的真实已知攻击，按设置记录来源、子型编号、判决和两个距离。margin 为距离减 Normal 阈值，正值拒识。percentile 是真 Normal 验证样本中距离不大于该值的比例，取值 0～1。ties 按实际距离判决。summary/profiles.csv 按去向汇总中位数和训练重合数量，这里的 both_alert 仅覆盖原预测正常者。空组不写行。
5. raw_overlap 为 E0 清洗特征分组重合，exact 为本折预处理后 68 维完全重合，near 为训练最近样本最大坐标差大于 0 且不超过 0.0001，沿用 E8-A 探索性定义。重合标记仅用于事后解释，不改变判决。跨折和跨预算重复出现的样本不得相加作为独立观测。

## Bot 专项统计

在仓库根目录使用已有 E9 的九份 samples.csv。无需重新生成 E9、读取 E0 特征库或调用 GPU。

```bash
bash experiments/research_1/e9/run_bot.sh
cat outputs/research_1/e9_bot_68d/summary/report.md
```

默认从 outputs/research_1/e9_68d/{portscan,brute_force,ddos}/seed_{42,17,2026}/samples.csv 读取，检查来源键、判决及跨工作点记录一致性。--root 指定包含三个家族的输入目录，--output 指定独立结果目录。输入或程序变化时改用新目录。仅有 scores-only 归档时可以指定 --root outputs/research_1/e9_scores_68d，近重复等未提供的指标留空。

- counts.csv 分折列出原 K2 和五档预算。Bot 占比 = 仅 M2 放行的 Bot 数 / 所有类别仅 M2 放行的数量。条件放行率仅以原预测为 Normal 的 Bot 为分母，均告警也限此子集。无法从 samples.csv 推算全部 Bot 的无条件漏放率。缺少某档配对时标为 missing。
- profiles.csv 按判决去向列出中心、近邻距离及余量与验证分位的四分位数、重合数及比例。m2_only 是新增，m0_only 是找回。m2_only_clean 仅作敏感性描述，从新增中去除变换后完全重合与近重复。重合标记来自整个训练库，无法据此确认近邻类别或误标。
- sources.csv 按文件和从第 1 行起的万行段分别统计，按新增数降序、文件编号与行号升序排序。added_share 为该段占全部新增 Bot 的比例，population_share 为该段占原预测正常 Bot 的比例，added_rate 为该段原预测正常 Bot 中仅 M2 放行的比例。前五段只取有新增的段。行号仅用于定位，集中度本身不能证明成因。
- inputs.json 记录输入指纹。每折各自评价，不跨预算或划分汇总重复记录。
