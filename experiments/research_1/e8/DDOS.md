# E8 与 E8-A · DDoS 完整留出

实验沿用 Brute Force 轮换留出的协议。DDoS 共 128,027 条，全部作为未知测试。已知类依次为 Normal、DoS、PortScan、Brute Force、Web Attack、Bot。Infiltration 与 Heartbleed 独立封存。每次划分重新拟合预处理、训练 C4 并建立参考库。SEED 只控制已知数据划分，训练种子固定为 42。

## 在 A100 仓库运行

使用原有 .venv 和一张可见 CUDA GPU。若通过补丁同步，将 e8-ddos.patch 放到 /data/zr/paper 下，在原 Brute Force 版本上执行一次。已同步本次代码时跳过补丁步骤。

```bash
cd /data/zr/paper
git apply --check e8-ddos.patch && git apply e8-ddos.patch
```

先跑划分 42。日志出现 E8-A complete 后检查两份报告。退出 tail 不会停止实验。

```bash
cd /data/zr/paper
SEED=42 nohup bash experiments/research_1/e8/run_ddos_a100.sh > e8_ddos42.log 2>&1 &
tail -f e8_ddos42.log
```

```bash
cat outputs/research_1/e8_68d/ddos/seed_42/summary/report.md
cat outputs/research_1/e8_a_68d/ddos/seed_42/report.md
```

核对分母、类别顺序、可行工作点和三种未知去向后，按原方案依次跑另两次划分。若 17 失败，先修复再继续。

```bash
cd /data/zr/paper
nohup bash -ec 'for seed in 17 2026; do
    SEED="$seed" bash experiments/research_1/e8/run_ddos_a100.sh
done' > e8_ddos17_2026.log 2>&1 &
tail -f e8_ddos17_2026.log
```

## 数据、校准与核验

- 脚本先用临时合成数据运行 CPU 测试。正式训练前只读复核 PortScan/42 归档和跨划分诊断。默认 PORT_E8 为 outputs/research_1/e8_68d/portscan/seed_42，PORT_CROSS 为 outputs/research_1/e8_a_68d/portscan_cross。缺失或不匹配时停止。
- 先查 data/research_1/e0_85_68d/ddos/seed_42，再查 data/research_1/e0_85_68d_e8/ddos/seed_42。其他划分替换末尾种子。两处都缺少完成标记时，先回归核验再从 CSV_DIR（默认 data/cicids2017_85/csv）生成后一处。DDOS_DATA 可直接指定本折 E0 目录。
- 每折按 E0 映射校验类序、分母、来源与分组隔离。仅用已知验证集锁定原五档 q、K1/K2 及五档预算。K2 要求 KRR ≥ 95%、FAR ≤ 3%。锁定后才读取测试数组。主表保留 AcceptAll、M0、MSP、G1、G2、G3、M2。细网格四种近邻方法各五档，验证 FAR 上限为 1%、1.5%、2%、2.5%、3%。不可行项跳过测试并列明。
- summary/subtypes.csv 只含 DDoS 一种标签，计数与全量一致。比较时分别报告拒识、误认已知攻击、正常放行以及实际测试 FAR、KRR、最低 CAR 和已知攻击漏放。E8-A 按未知、误分类已知攻击、真实正常三组统计，分母限原预测正常者。全部可行时 crossings.csv 共 36 行，transitions.csv 共 90 行。同一批未知流量跨种子和预算不累加。
- E8_OUT、E8A_OUT 可分别覆盖输出目录。重启时校验已完成阶段。不要并发写同一路径。共享源码哈希已变化，已有其他家族归档可只读使用，重跑旧任务时请用原版本或新目录。当前入口仅做同折重放，跨划分逐条对齐需另行分析。

仅重跑冻结后的诊断可在仓库根目录执行以下命令，使用默认输出路径。

```bash
.venv/bin/python -m experiments.research_1.e8_a.ddos --seed 42
```
