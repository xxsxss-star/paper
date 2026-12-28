"""Generate compact fold-wise comparisons without pooling reused test records."""
from ..e1.storage import table
from ..e8_a.report import md


def pct(v):
    return "—" if v is None else f"{v:.4%}"


def publish(folder, summaries, full):
    lines = ["# E9 · 已知攻击漏放诊断", "",
             f"共 {len(summaries)} 折。按真实已知攻击统计放行为 Normal 的数量。"
             "新增指仅 M2 放行，找回指仅 M0 放行。各折及预算复用样本，不累加。",
             "", "## 原 K2 逐类转移", "",
             "漏放率分母为该类全部测试样本，条件放行率分母仅为原预测正常者。"]
    tables = {k: [r for s in summaries for r in s[k]] for k in ("pairs", "profiles", "metrics")}
    for key, rows in tables.items():
        if rows:
            table(folder/(key+".csv"), rows)
    md(lines, ["留出", "划分", "真实类别", "总数", "预测正常", "均放行", "新增", "找回",
               "均告警", "净差", "M0 → M2 漏放率", "M0 → M2 条件放行率"],
       [[r[k] for k in ("family", "seed", "label", "n", "predicted_normal", "both_pass",
                        "m2_only", "m0_only", "both_alert", "net")]+
        [pct(r["M0_"+k])+" → "+pct(r["M2_"+k]) for k in ("rate", "conditional")]
        for r in tables["pairs"] if r["setting"] == "main"])
    lines += ["", "## 原 K2 新增与找回样本", "",
              "距离余量为距离减去 Normal 阈值，正值表示拒识。分位按真实正常验证集的经验分布计算。"
              + ("近重复排除完全重合，按变换后 68 维最大坐标差不超过 0.0001 统计。"
                 if full else "仅重放分数，未核查近重复。")]
    md(lines, ["留出", "划分", "方向", "数量", "完全重合", "近重复", "M0 余量中位数",
               "M2 余量中位数", "M0 分位中位数", "M2 分位中位数"],
       [[r["family"], r["seed"], "新增" if r["outcome"] == "m2_only" else "找回",
         r["n"], r["exact"], r.get("near", "—")]+
        [f'{r[m+"_margin_median"]:.6g}' for m in ("M0", "M2")]+
        [pct(r[m+"_percentile_median"]) for m in ("M0", "M2")]
        for r in tables["profiles"] if r["setting"] == "main"
        and r["outcome"] in ("m2_only", "m0_only")])
    lines += ["", "## 原 K2 与相同验证 FAR 上限", "",
              "以下每项均按 M0 → M2 排列。测试 FAR 仍可能不同。无可行点时跳过配对。"
              "主表与细网格 3% 档分开列示。metrics.csv 包含全部五种方法及不可行项。"]
    rows = []
    for s in summaries:
        by = {(r["setting"], r["method"]): r for r in s["metrics"]}
        for (setting, method), a in by.items():
            if method != "M0":
                continue
            b = by[setting, "M2"]
            row = [a["family"], a["seed"], setting]
            for k in ("q", "far", "krr", "attack_pass_n", "attack_pass", "unknown_pass",
                      "unknown_pass_rate"):
                row.append(" → ".join("不可行" if r["q"] is None else
                           pct(r[k]) if k in ("far", "krr", "attack_pass", "unknown_pass_rate")
                           else str(r[k]) for r in (a, b)))
            rows.append(row)
    md(lines, ["留出", "划分", "设置", "q", "测试 FAR", "测试 KRR", "已知漏放", "已知漏放率",
               "未知漏放", "未知漏放率"], rows)
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
