"""Compact tables for E11. Raw measurements are kept next to the report."""
from statistics import median
from ..e8_a.report import md
from .bench import METHODS


def mib(n):
    return "—" if n is None else f"{n/2**20:.3f}"


def publish(folder, o, key, builds, stats, rates, mix, model_bytes):
    lines = ["# E11 · DoS / 42 存储与推理开销", "",
             f"{key['device']}，PyTorch {key['torch']}，CUDA {key['cuda']}。C4 前向 FP32，"
             f"距离 FP64，k={key['k']}，精确扫描每块 {key['block']} 行。模型状态 {model_bytes:,} 字节。",
             "", "## 建库和原工作点", "",
             "训练输入在主存，建库预热一次。时间为各次中位数，含前向、嵌入回传、整理和上传，排除磁盘读取与校准。"
             "库只计常驻参考向量，另存六个 FP64 阈值。FAR 和未知漏放率取冻结的完整测试集。"]
    rows = []
    for m in METHODS:
        part = [r for r in builds if r["method"] == m]
        r = part[0]
        rows.append([m, key["q"][m], r["rows"], r["bank_bytes"], mib(r["bank_bytes"]),
                     *[f"{median(x[k] for x in part):.2f}" for k in ("embedding_ms", "pack_ms", "total_ms")],
                     mib(max((x["peak_bytes"] or 0) for x in part) or None),
                     f"{rates[m]['far']:.4%}", f"{rates[m]['unknown_pass']:.4%}"])
    md(lines, "方法 q 向量数 参考字节 库MiB 嵌入ms 整理ms 总ms 建库峰值MiB FAR 漏放率".split(), rows)
    lines += ["", "## 同序输入的在线推理", "",
              f"每个测试集抽取 {o.rows} 条，前 {o.single} 条单独测量。批量 {o.batch}，"
              f"各模式预热 {o.warmup} 次、重复 {o.repeats} 轮。单条每次同步，吞吐按整轮同步的耗时中位数计算。",
              "search 从嵌入和预测类别计算距离，含按类路由。full 从设备上的 68 维输入到设备上的最终判决。"
              "不含文件读取、预处理或外部传输。峰值为 PyTorch 活跃分配，增量相对预热后基线。"]
    rows = []
    for s in stats:
        if s["batch"] != 1:
            continue
        b, = [r for r in stats if r["batch"] != 1 and
              all(r[k] == s[k] for k in ("method", "scope", "split"))]
        rows.append([s["split"], s["method"], s["scope"], f"{s['median_ms']:.4f}",
                     f"{s['p95_ms']:.4f}", f"{b['rows_s']:.1f}", mib(s["peak_bytes"]),
                     mib(b["peak_bytes"]), mib(b["extra_bytes"])])
    md(lines, "测试集 方法 范围 单条P50ms 单条P95ms 批量条每秒 单条峰值MiB 批量峰值MiB 批量增量MiB".split(), rows)
    lines += ["", "## 负载与复核", "",
              "按冻结预测类别展示样本数。时延只适用于所列硬件、输入构成和实现。"]
    md(lines, "测试集 类别 训练库 单条 批量".split(), [list(r.values()) for r in mix])
    issues = [r for r in stats if r["scope"] == "full" and (r["pred_diff"] or r["decision_diff"])]
    if issues:
        lines += ["", "**注意：计时形状下存在与原判决不一致的样本，须复核后再引用。**"]
        md(lines, "测试集 方法 批量 分母 预测差 判决差".split(),
           [[r[k] for k in ("split", "method", "batch", "n", "pred_diff", "decision_diff")] for r in issues])
    else:
        lines += ["", "两种批量下的抽样预测及判决均与原归档一致。"]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
