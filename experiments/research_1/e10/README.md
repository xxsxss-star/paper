# E10 近邻数敏感性

在原 A100 环境从仓库根目录运行。默认依次处理 DoS、PortScan、Brute Force、DDoS 的 42、17、2026 三次划分，不重新训练。只使用原训练集的完整 B1 参考库。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1
python -m unittest experiments.research_1.e10.test_e10 -v
python -u -m experiments.research_1.e10 --check
python -u -m experiments.research_1.e10
cat outputs/research_1/e10_68d/summary/report.md
```

- 预检只检查归档关联、权重文件与 E0 元数据。正式运行使用 CUDA，按折校验 E0 分组、来源与文件摘要。DoS 按 E5 的 E0、C4 指纹定位原模型，其余读取 E8。多个 E5 候选时，DoS/42 优先核对 E7 锁定的 E5 摘要及 E0、C4 指纹。缺少 E7 记录的划分按补充实验 B 的 sources.json 配对。无法唯一匹配时列出候选，可用 `--e5-root outputs/research_1/e5_68d` 选定原归档目录。另一个仓库根目录可用 `--root` 指定。
- 只跑一折可加 `--family brute_force --seed 42`。其余家族参数为 dos、portscan、ddos。部分运行的汇总目录带家族和划分后缀。正式全量运行会复用已校验阶段。中断后重跑同一命令，未完成的阶段从头计算。若版本或输入变化，用独立的 `--output` 目录。
- 复用冻结 C4 归一化嵌入。按 E5 的双精度欧氏距离和分块大小，一次保留最小的 20 个距离并提取第 5、10、20 项。验证集按真实类别定半径，按预测类别模拟部署。每个 k 独立从 0.95 至 0.99 的五档 q 中取满足 KRR ≥ 95%、FAR ≤ 3% 的最小值。不可行项跳过测试。原 k=10 保持主结果，核验 q、各类半径和原 E5/E8 两个测试集的逐条来源、标签、预测、判决。任何不符均停止。
- 每折 `locked/` 保存验证距离、15 个候选及冻结工作点，`evaluation/` 保存三档距离和可行判决。全量 `summary/` 中 metrics.csv 包含测试 FAR、KRR、最低攻击 CAR、已知攻击及 Bot 漏放、未知三种去向等。subtypes.csv 分列所有子型，comparisons.csv 逐条统计相对 k=10 的新增及找回。各 k 分别校准，实际测试 FAR 可能不同。三折等权平均，不能将复用的未知样本合并为独立观测。
