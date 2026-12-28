# Brute Force 和 DDoS 跨划分诊断

在仓库根目录激活原实验环境后运行。默认先处理 Brute Force，再处理 DDoS。仅用 CPU 读取冻结的 E0、E8 文件，无需重新训练或重新选点。

```bash
python -u -m experiments.research_1.e8_a.cross_holdout --workers 4
```

可用 `--family brute_force` 或 `--family ddos` 单独运行。默认从 `outputs/research_1/e8_68d` 读取两家族的 42、17、2026 归档，按训练指纹在 `data/research_1/e0_85_68d` 和 `data/research_1/e0_85_68d_e8` 查找对应输入。自定义 `--e8-root` 与可重复的 `--data-root` 都传家族目录的上一级。缺少原工作点、归档不一致或来源无法配对时终止。

结果在 `outputs/research_1/e8_a_68d/{brute_force,ddos}_cross/`。已有结果会校验，输入或版本变化时请用 `--output` 另指定父目录。

- 先读 `report.md`。FTP 和 SSH 分开统计，共享本折模型和阈值。三组配对从 42 到 17、42 到 2026、17 到 2026，反方向可转置同一矩阵。
- `matrix.csv`、`decomposition.csv`、`shifts.csv` 覆盖 main（K2）、K1 与五档验证 FAR 上限。放行净差分解为预测变化组与两折均预测正常组，预测未变且非正常者无法放行。分位按真实正常验证距离小于等于样本距离的比例计算，判决仍按原距离。划分同时影响训练、参考库和校准，分解只描述转移。
- `operating.csv`、`bands.csv`、`cdf.csv` 对照各折工作点与正常验证分位。后两表仅包含原预测正常的未知样本。`predictions.csv` 按原预测类别拆解 M0 与 M2 接纳数。`crossings.csv` 重新计算同折距离越界。
- `sources.csv`、`concentration.csv` 按原 K2 放行翻转统计来源段和原始特征组。`matched.npz` 按来源排序，ids 高 32 位是文件编号，低 32 位是原行号。映射与输入指纹在 `inputs.json`。近重复以每折 68 维输入对整座训练库查询，成对清理同时排除任一折完全重合及近重复。
