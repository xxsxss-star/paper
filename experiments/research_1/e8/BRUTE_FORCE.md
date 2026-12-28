# E8 与 E8-A · Brute Force 联合留出

## A100 运行

在原 paper 仓库执行。使用已有 .venv 和一张可见 CUDA GPU，诊断阶段用 CPU。

```bash
cd /data/zr/paper
git pull --ff-only origin main
SEED=42 nohup bash experiments/research_1/e8/run_brute_force_a100.sh > e8_brute42.log 2>&1 &
tail -f e8_brute42.log
```

Ctrl+C 只退出 tail。等待日志出现 E8-A complete，再查看两份报告。

```bash
cat outputs/research_1/e8_68d/brute_force/seed_42/summary/report.md
cat outputs/research_1/e8_a_68d/brute_force/seed_42/report.md
```

## 数据与校验

- 先运行小型 CPU 测试。正式实验读取 PortScan/42 的 E8 归档和 E8-A 跨划分归档，重算验证选点，核对主表、K1/K2、20 个预算工作点及三组样本的 36 个双向重放配对。缺失或不一致时停止。无需重训 PortScan。
- 自动寻找 Brute Force 的 E0 折，顺序为 `data/research_1/e0_85_68d/brute_force/seed_42`、`data/research_1/e0_85_68d_e8/brute_force/seed_42`。两处均缺失时，从原始 8 个 CSV 生成后者。新建 E0 前与正式训练前均会做 PortScan 回归。
- FTP-Patator 7,938 条与 SSH-Patator 5,897 条联合留出，共 13,835 条。六个已知类为 Normal、DoS、DDoS、PortScan、Web Attack、Bot。Web Attack - Brute Force 保留在 Web Attack。Infiltration 和 Heartbleed 继续独立封存。类别顺序、分母、子型编号均核对本折 E0。
- 本折独立拟合预处理、训练 C4、建立训练参考库。沿用 68 维输入、64 维归一化嵌入、第 10 近邻和欧氏距离。各组只用已知验证集选点，锁定后再读取测试数组。训练种子固定 42。SEED 仅指定已知集划分，另支持 17、2026，单次只执行一个划分。

## 输出和解释

1. E8 的 summary/ 含主表、K1/K2、五档验证 FAR 预算及配对差。主实验按原五档 q 取最小可行点，KRR ≥ 95%，K2 另要求 FAR ≤ 3%。细网格为 0.9500 至 1.0000，步长 0.0001，四种近邻的五档预算独立选点。不可行时展示验证缺口，跳过对应测试和配对。
2. summary/subtypes.csv 给出所有可行设置下两个子型各自的三种去向、条数与比例，核对计数和全量一致。子型使用联合留出模型和相同阈值，不按子型重校准。
3. E8-A 先核验归档、来源编号、预测、子型与近邻判决。crossings.csv 分别统计原预测为 Normal 的未知合计、FTP、SSH、误分类已知攻击和真实正常。比较 G2−G1、M2−G3。放行差为负表示少放行，真实正常组的负值表示增加误报。base 和 target 为全库及类内各自的阈值。两条路径和符号见 [E8-A 说明](../e8_a/README.md)。
4. 明显增大使用平方距离增量超过 1e−12，仅用于描述。越界使用原始距离。larger_no_cross 细分为仍放行和仍拒识。offset 列为距离减少放行与阈值增加放行两项净差的重叠幅度，按两种顺序各算一次。合计与子型分别计算，抵消量不可相加。该表的分母只含预测正常者，与 E8 全量表不同。
5. 逐类 CAR 及阈值见 thresholds.csv，正确接纳变化见 class_effects.csv。distances.csv、transitions.csv、changed.csv、attack_by_class.csv 沿用既有 E8-A 口径。三次划分间的样本匹配留到其他划分完成后进行。

## 路径覆盖与恢复

脚本支持环境变量 PORT_E8（默认 `outputs/research_1/e8_68d/portscan/seed_42`）、PORT_CROSS（默认 `outputs/research_1/e8_a_68d/portscan_cross`）、BRUTE_DATA（本折 E0 目录）、CSV_DIR（默认 `data/cicids2017_85/csv`）、E8_OUT 和 E8A_OUT（各自的 seed 目录）。切勿并发写入同一目录。相同版本重启会校验已完成阶段，版本或输入不符时另设输出目录。旧 PortScan 文件只读，若主动重跑旧任务，新代码哈希可能要求另设输出。

若 E8 已成功，单独重跑诊断可用以下命令。

```bash
cd /data/zr/paper
source .venv/bin/activate
python -u -m experiments.research_1.e8_a.brute_force --seed 42
```

自定义路径用 --e8 和 --output。仅核验 PortScan 归档可运行 `python -m experiments.research_1.e8 --family brute_force --regression-only`。
