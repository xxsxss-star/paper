"""Fold-level sensitivity results. No pooling of reused holdouts."""
from ..e1.storage import table
from ..e8_a.report import md


def publish(folder, results):
    def collect(name):
        return [dict(family=family, seed=seed, **row)
                for (family, seed), d in results.items() for row in d[name]]

    rows = collect("metrics")
    comparisons = collect("comparisons")
    sub = collect("subtypes")
    for name, data in (("metrics", rows), ("comparisons", comparisons), ("subtypes", sub)):
        if data:
            table(folder/(name+".csv"), data)
    lines = ["# E10 · 近邻数敏感性", "",
             f"共 {len(results)} 折。固定 C4 权重、完整 B1 和划分，各 k 独立在已知验证集按 K2 选点。"
             "k=10 逐条复现原 M2。不可行项不计算测试指标。所有 k 和划分共享部分样本，不能累加。",
             "", "## 1. 工作点与测试表现", "",
             "FAR、KRR 为测试值，Bot 漏放包含在已知攻击漏放中。未知误认指接纳为已知攻击。"]

    def fmt(r, key):
        v = r.get(key)
        if v is None:
            return "—"
        return f"{v:.4%}" if key in ("far", "krr", "urr", "unknown_pass", "min_car") else v

    def show(headers, keys, data):
        md(lines, headers.split(), [[fmt(r, key) for key in keys.split()] for r in data])

    show("留出 划分 k 状态 q FAR KRR 最低攻击CAR 已知漏放 Bot漏放 未知拒识率 未知误认 未知漏放 未知漏放率",
         "family seed k status q far krr min_car attack_pass_n bot_pass_n urr as_attack_n pass_n unknown_pass", rows)
    lines += ["", "## 2. 相对 k=10 的测试变化", "",
              "正数表示增加。百分点差在舍入前计算。各自校准后的测试 FAR 可能不同。"]
    base = {(r["family"], r["seed"]): r for r in rows if r["k"] == 10}
    delta = []
    for r in rows:
        if r["k"] == 10 or r["q"] is None:
            continue
        b = base[r["family"], r["seed"]]
        delta.append([r["family"], r["seed"], r["k"],
                      *[f"{100*(r[k]-b[k]):+.4f}" for k in ("far", "krr", "urr", "unknown_pass")],
                      *[r[k]-b[k] for k in ("attack_pass_n", "pass_n")]])
    md(lines, "留出 划分 k FAR差 KRR差 拒识率差 漏放率差 已知漏放差 未知漏放差".split(), delta)
    lines += ["", "## 3. 各家族等权折均值", "", "仅汇总同一家族三个 k 都可行的配对折，列出纳入折数。"]
    means = []
    for family in dict.fromkeys(r["family"] for r in rows):
        valid = [seed for (f, seed), d in results.items() if f == family and
                 all(r["q"] is not None for r in d["metrics"])]
        for k in (5, 10, 20):
            group = [r for r in rows if r["family"] == family and r["seed"] in valid and r["k"] == k]
            if group:
                means.append([family, k, len(group), *[f"{sum(r[field] for r in group)/len(group):.4%}"
                              for field in ("far", "krr", "attack_pass", "urr", "unknown_pass")]])
    md(lines, "留出 k 折数 FAR KRR 已知攻击漏放率 未知拒识率 未知漏放率".split(), means)
    lines += ["", "## 4. 未知子型", "", "同折各子型共享阈值。"]
    show("留出 划分 k 子型 总数 拒识 误认 漏放 漏放率",
         "family seed k subtype unknown_n reject_n as_attack_n pass_n unknown_pass", sub)
    lines += ["", "逐条配对的新增与找回见 comparisons.csv。每折 locked/candidates.csv 保存验证候选，"
              "metrics.csv 保留逐类接纳率、校准和测试指标。"]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
