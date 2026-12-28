"""Full test denominators, known-class costs and signed paired differences."""
from ..e1.storage import table


def md(lines, headers, rows):
    lines.extend(["", "| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)])
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Wrong report column count")
        lines.append("| "+" | ".join(map(str, row))+" |")


def pct(r, key):
    return "—" if r.get(key) is None else f"{r[key]:.4%}"


def summary(r):
    q = "无可行点" if r["status"] == "infeasible" else r.get("q") or "—"
    cells = [q, *[pct(r, k) for k in ("val_far", "val_krr", "far", "krr", "correct_accept")],
             r.get("attack_pass_n", "—"), pct(r, "min_car"), r.get("limiting_class", "—")]
    for key, n in (("urr", "reject_n"), ("unknown_as_attack", "as_attack_n"), ("unknown_pass", "pass_n")):
        cells.append(f"{r[n]:,}（{pct(r, key)}）" if n in r else "—")
    return cells


def publish(path, results, best, classes, seed=42, family="PortScan"):
    for name, rows in results.items():
        table(path/(name+".csv"), rows)
    base = results["metrics"][0]
    lines = [f"# E8 · {family} / {seed}", "",
             f"本折 C4 最佳轮次 {best['epoch']}，验证 Macro-F1 {best['macro_f1']:.6f}。"
             f"已知测试 {base['known_n']:,} 条，正常 {base['n_Normal']:,} 条，{family} {base['unknown_n']:,} 条。",
             "", "G1 全库全局阈值，G2 类内全局阈值，G3 全库逐类阈值，M2 类内逐类阈值。"
             f"已知攻击漏放统计真实已知攻击中被放行为正常的条数。末三列仅统计 {family}。",
             "", "## 原五档主实验"]
    headers = ["q", "验证 FAR", "验证 KRR", "测试 FAR", "测试 KRR", "正确接纳率", "已知攻击漏放",
               "最低 CAR", "限制类", "拒识", "误认攻击", "正常放行"]
    md(lines, ["方法", *headers], [[r["method"], *summary(r)] for r in results["metrics"]])
    lines += ["", "## M2 校准 · K1 仅约束已知保留，K2 另约束正常误报"]
    md(lines, ["规则", "可行 q", *headers], [[r["rule"], "、".join(map(str, r["feasible_q"])) or "无",
                                          *summary(r)] for r in results["calibration"]])
    lines += ["", "## 细网格 · 相同验证 FAR 上限", "",
              "各档共享同一批样本。验证上限相同仍需比较实际测试 FAR。"]
    md(lines, ["预算", "方法", *headers],
       [[f"{r['budget']:.1%}", r["method"], *summary(r)] for r in results["budgets"]])
    lines += ["", "## 配对差值", "",
              "差值为左减右，率差单位为百分点。双向转移从右侧方法到左侧方法。"
              "放行差小于零表示少漏放，误报差大于零表示多误报。"]
    rows = []
    for r in results["pairs"]+results["budget_pairs"]:
        cells = ["主表" if r["budget"] is None else f"{r['budget']:.1%}", r["contrast"]]
        for k in ("far_pp", "false_alarms_delta", "unknown_pass_pp", "pass_n_delta", "pass_to_reject",
                  "reject_to_pass", "urr_pp", "krr_pp", "correct_accept_pp", "min_car_pp"):
            cells.append("—" if k not in r else (f"{r[k]:+.4f}" if k.endswith("_pp") else r[k]))
        rows.append(cells)
    md(lines, ["预算", "配对", "FAR 差", "误报数差", "放行差", "放行数差", "放行转拒识",
               "拒识转放行", "拒识差", "KRR 差", "正确接纳差", "最低 CAR 差"], rows)
    lines += ["", "## 逐类正确接纳数与 CAR", ""]
    classes_table, missing = [], []
    for key in ("metrics", "calibration", "budgets"):
        for r in results[key]:
            label = {"metrics": "主表", "calibration": r.get("rule"), "budgets": "预算"}[key]
            if key == "budgets":
                label = f"{r['budget']:.1%}"
            if r["status"] == "infeasible":
                missing.append(f"- {label} {r['method']} 无可行点。最近验证 q={r['val_q']}，"
                               f"KRR 缺口 {100*r['krr_gap']:.4f}、FAR 超额 {100*r['far_gap']:.4f} 个百分点。")
                continue
            classes_table.append([label, r["method"], *[f"{r['correct_n_'+c]:,}（{pct(r,'car_'+c)}）"
                                                        for c in classes]])
    md(lines, ["设置", "方法", *[f"{c} / {base['n_'+c]:,}" for c in classes]], classes_table)
    if "subtypes" in results:
        lines += ["", "## 留出子型", "", "子型共享全折工作点，比例分母为各子型全部流量。五档预算明细见 subtypes.csv。"]
        md(lines, ["设置", "方法", "子型", "分母", "拒识", "误认攻击", "正常放行"],
           [[r["setting"], r["method"], r["subtype"], r["n"],
             *[f"{r[k]:,}（{r[k]/r['n']:.4%}）" for k in ("reject_n", "as_attack_n", "pass_n")]]
            for r in results["subtypes"] if r["setting"] in ("main", "K1", "K2")])
    lines += ["", "## 不可行设置", "", *(missing or ["无"]), "",
              "无可行点时仅展示最近验证候选，无测试指标。单折结果不代表其他家族或其他划分。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
