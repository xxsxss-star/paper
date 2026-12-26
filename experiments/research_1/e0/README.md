# 研究一 E0 · TrafficLabelling 85 列预处理与 68 维输入

从原始 CSV 开始准备六家族实验。只用 CPU、NumPy 和 pandas，不需 PyTorch、旧版缓存或旧模型。不要调用上层旧的 `experiments.research_1.run`。

本版在原 62 维基础上恢复目的端口、包长方差、双向平均段长和双向子流字节数。**重新从 CSV 分组、划分和拟合**，不覆盖旧目录 `data/research_1/e0_85/`。参见[逐列取舍与验收清单](研究内容一E0_数据预处理与85列特征取舍.md)和[研究一实验方案](研究内容一实验设计_共享分位数多约束校准.md)。

## 在服务器运行

使用已有的 `.venv` 即可。首次部署建议 Python 3.10–3.12，先在仓库根目录运行 `python3 -m venv .venv`，激活后用 `python -m pip install -r experiments/research_1/e0/requirements.txt` 安装依赖。

```bash
cd /data/zr/paper
git pull --ff-only origin main
source .venv/bin/activate
python -m unittest experiments.research_1.e0.test_e0 -v
python -u -m experiments.research_1.e0 --family dos --seed 42
cat data/research_1/e0_85_68d/dos/seed_42/data_audit_report.md
```

默认读取 `/data/zr/paper/data/cicids2017_85/csv` 下直接放置的 8 个 CSV，默认写到仓库内的 `data/research_1/e0_85_68d/`。目录包含流量元数据，应保留在本机或授权服务器，不提交到 Git。第一次建议先检查 DoS/42，然后生成其余折。

```bash
python -u -m experiments.research_1.e0 --all
```

- 单折可选 `dos`、`ddos`、`portscan`、`brute_force`、`web_attack`、`bot` 和种子 42、17、2026。例子为 `--family web_attack --seed 17`。
- `--audit-only` 只核查数据并保存来源和元数据。可显式传入 `--csv-dir` 及 `--output`。一次运行读一遍数据构造内存数组，所有折串行处理。单折约 0.83 GiB，全部 18 组建议至少预留 20 GiB 磁盘及 8 GiB 可用内存。
- 每折先在独立临时目录生成，全部文件落盘并写好 complete.json 后整体发布。重复运行会重读 CSV 并校验已完成的目录，验证通过后跳过。源文件、程序、环境版本或输出发生变化时拒绝混用，改用新的 `--output`。同一个输出目录只运行一个进程。
- 推荐保存运行日志，例如 `python -u -m experiments.research_1.e0 --all > e0_68d_all.log 2>&1`。每折看到 `Complete` 或 `Verified, skipping` 才表示成功。

## 输入检查

要求原始的 CICIDS2017 TrafficLabelling 导出，支持 UTF-8 和原始 Web Attack 的 Windows-1252 横线。按精确表头和列号读取，两个 Fwd Header Length 列分别处理。原始编号不计表头，首条为 1，删除空记录之前即确定。空列记录单独计数。异常行、无法识别的标签、与原始标签规模不符、全零或重复列条件失效会报错，排查后再继续。不要拼接多份副本。

- 原始有效 2,830,743 条，主实验 2,830,696 条。原始解压版另含 288,602 条全空记录。Infiltration 36 条和 Heartbleed 11 条单独封存。
- 仅 FTP/SSH-Patator 归入 Brute Force。Web 暴力破解、XSS 和 SQL 注入整体归 Web Attack。留出一个攻击家族后，Normal 与另五个攻击家族成为 6 个已知类。
- 主输入用原始第 5、8–36、41–61、70、72、73–84 列，按原顺序共 65 列，末尾为协议 0、6、17 三维独热。协议异常时三位全零并报告数量。IP、源端口、时间戳、流标识和标签不作为特征。
- 目的端口限 0–65535 的整数，其他数值记缺失。非有限值、负数及窗口哨兵值记缺失。负值或无效持续时间影响的速率也记缺失。对已知数据以清洗后的 66 个字段做 128 位指纹分组。标签冲突时整组分配。联合标签组和较大组优先按各类剩余配额分配，其他组按类别随机排列后按累计样本数中点划入约 70% / 15% / 15%。比例有偏差时保留真实比例。
- 仅用本折训练集拟合填补和标准化。二值标志用众数，目的端口与连续值用中位数填补后 log1p 和总体标准差标准化。全缺或常量列固定为零。输出 float32。未知标签和重合统计只用于冻结方案后的评价。

## 首折验收

留出 DoS、种子 42 时，报告首行应显示输入 68 维。检查三个已知集合两两之间的“原输入”重合组数均为 0。对同一份原始数据，本地参考值为训练集 PortScan 111,251 条、63,687 个独立输入组，未知 DoS 共 252,661 条。变换后仍可能重合，应保留报告及重合标记。分组依据已改变，不能用新旧结果差值单独衡量目的端口的作用。

## E1 读取约定

`source/` 目录的 source_audit.json 记录原始表头、SHA256、编码、各类和异常数。metadata.csv.gz 仅供追溯，含原始文件名、源行号、原始标签、家族与 6 个追溯字段（含目的端口副本）。provenance.json 记录输入和程序指纹及环境。各折在 `<family>/seed_<seed>/` 下。

| 产物 | 用途 |
|---|---|
| train.npz、validation.npz | 训练模型和校准，全部为已知类 |
| known_test.npz、unknown_test.npz、extra_test.npz | 参数冻结后评价已知、留出家族和两种补充攻击 |
| preprocessor.json | JSON 格式的训练集统计量，配合 processing.transform 应用到同序清洗字段 |
| feature_names.json、label_mapping.json | 68 维列序、已知类编号顺序、原始子型顺序 |
| split_manifest.json | 文件编号、分层行数、重复冲突、缺失值、重叠审计 |
| data_audit_report.md | 首先阅读此表确认各类规模、划分偏差和碰撞 |
| complete.json | 当前折的校验信息和文件 SHA256 |

使用 `np.load(path, allow_pickle=False)`。只将 `X` 输入模型，目标 `y` 为 0–5（Normal 为 0），两类未知测试文件的 y 统一为 −1。训练交叉熵时转换为 int64。每个文件的 `file_id` 为 split_manifest.json 中 files 的从零开始下标，与从 1 开始的 `source_row` 联合确定原始记录。`subtype_id` 是原始子型下标。三者均不进入训练特征。

`group` 和 `transformed_group` 分别为66 个清洗字段和 68 维变换后指纹。已知集合间原输入组必须互斥。因填补、常量归零和浮点舍入，变换后可能出现相同向量，报告列出组数及分家族行数。所有非训练文件另有 `overlap_train` 和 `overlap_train_after` 两个布尔标记，已知测试还提供 `overlap_validation_after`。主结果保留所有行，另按重合标记报告无重合子集的指标及分母。不要用未知测试重合信息调整训练、选点或删除样本。
