# E4 已知流量特征分布与单中心支持域诊断

只使用 DoS 留出、seed 42 的已知训练和验证特征。默认从 `outputs/research_1/e1_68d/dos/seed_42/fit/C4` 读取 complete.json、train_features.npz 和 validation_features.npz。用 `data/research_1/e0_85_68d/dos/seed_42` 的元数据及训练、验证文件核对哈希、标签和样本 ID。可用 --c4、--data、--output 指定路径。不读测试数组，不训练分类器。

## A100 运行（Bash）

沿用原 .venv，安装绘图和 UMAP 依赖时锁定已有数值计算库版本。

```bash
(
  set -e
  cd /data/zr/paper
  git switch main
  git pull --ff-only origin main
  source .venv/bin/activate
  python -m pip install -c <(python -m pip freeze | grep -Ei '^(numpy|scipy|scikit-learn|torch)==') -r experiments/research_1/e4/requirements.txt
  OMP_NUM_THREADS=1 python -m unittest experiments.research_1.e4.test_e4 -v
  python -u -m experiments.research_1.e4 --check
  nohup python -u -m experiments.research_1.e4 > e4_known_dos42.log 2>&1 </dev/null &
  echo "PID $!"
)
```

预检校验特征和 GPU 近邻计算，不写实验结果。首次导入 UMAP 可能需要等待编译。正式运行按类别保存，可重复同一命令跳过已完成的类别。不要并发写入同一目录。全量 Normal 近邻检索最耗时，日志每 32 批显示一次进度。

```bash
cd /data/zr/paper
tail -n 20 e4_known_dos42.log
OUT=outputs/research_1/e4_known_68d/dos/seed_42
cat "$OUT/summary/report.md"
head -n 7 "$OUT/summary/bands.csv"
```

## 读图与统计

1. **投影图**　summary/overview.png 为六类总览，每类目录的 projection.png 展示本类。PCA 和 UMAP 只拟合训练样本，点为验证样本，X 为投影后的归一化训练中心。总览每类每个集合最多抽 1500 条，单类最多 5000 条。不同图坐标不共享，二维分离不能单独证明存在多个群体。
2. **距离与方向**　geometry.png 展示到中心的距离分布及验证集中心距离与第 10 近邻距离的关系。summary/geometry.csv 提供分位数、中心附近的第 10 近邻距离、前两主成分累计解释率和解释 90% 方差的维数。全量 64 维按真实类统计，沿用 B1 中心和 E3-2 的 q=0.97 几何半径，不模拟分类器决策。
3. **局部样本支撑**　全量验证样本与同类全部训练记录分块计算双精度欧氏距离，保留重复记录。第 10 近邻距离超过本类验证集第 95 百分位标为相对稀疏。summary/bands.csv 按中心距离的验证分位数划分，区间左开右闭，并列距离可能导致空区间。注意 overlap 列记录与训练输入变换后重合的行数。各类 distances.npz 保存逐行距离、验证样本 ID、重合标记及探测配对索引。
4. **几何探测**　每类从半径内最多抽 4096 条验证样本。在单位球面上固定到中心的距离，随机改变方向，比较真实点和配对探测点的稀疏比例。随机方向可能偏离真实数据所在区域，探测结果不能代表未知流量的误接纳率。
5. **分群稳定性**　summary/clusters.csv 中单中心使用全部训练样本。多中心使用每类最多 5 万条固定训练样本，K-Means 分别取 2、4、8、16 个中心，归一化后对同一验证集按最近中心分群。报告两次初始化种子（42、43，各 n_init=3）的平均距离、相对单中心降幅、两次验证分群的调整兰德指数 ARI 和最小群占比。退化的聚类标为 degenerate。距离随中心增多而缩短很常见，需结合稳定性和群体规模判断。该步骤只诊断结构，不改变原模型。
