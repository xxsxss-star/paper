"""Compact Chinese report; complete diagnostics live in adjacent CSV files."""


def fmt(x):
    return "—" if x is None else f"{x:.7g}"


def pct(x):
    return "—" if x is None else f"{x:.3%}"


def md(lines, cols, rows):
    lines.extend(["", "| "+" | ".join(cols)+" |", "|"+"---|"*len(cols)])
    for row in rows:
        if len(row) != len(cols):
            raise ValueError("Inconsistent Markdown table")
        lines.append("| "+" | ".join(map(str, row))+" |")


def publish(path, tables):
    lines = ["# E8-A · DoS 与 PortScan 的第 10 近邻距离诊断", "",
             "两个独立训练的 seed 42 留出任务分别统计。main 为原 K2 选点，其余为验证 FAR 预算。"
             "每个任务内沿用冻结预测和原始阈值。不同任务间不逐条配对。",
             "", "## 1. 限制参考库后，距离是否改变？", "",
             "距离增量为类内减全库。精确相等按保存值统计，近似相等含精确相等，"
             "要求平方距离绝对差 ≤ 1e−12。明显增大或反向指平方距离差超出该容差。"
             "判决仍按原距离与阈值直接比较。距离相同无法确定十个邻居的身份或类别。"]
    names = {"unknown_all": "全部未知", "unknown_pred_normal": "未知预测正常",
             "Normal_as_normal": "正常预测正常", "attack_as_normal": "已知攻击预测正常"}
    md(lines, ["任务", "样本组", "条数", "精确相等", "近似相等", "明显增大", "反向条数",
               "增量均值", "增量中位数", "增量 P95"],
       [[r["family"], names[r["population"]], r["n"], pct(r["exact_rate"]), pct(r["close_rate"]),
         pct(r["larger_rate"]), r["smaller_n"], fmt(r.get("delta_mean")), fmt(r.get("delta_median")),
         fmt(r.get("delta_p95"))] for r in tables["distances"] if r["population"] in names])
    if any(r["smaller_n"] for r in tables["distances"]):
        lines.append("\n**核查提示**　出现超容差的类内距离小于全库距离记录，先核查数值精度及参考库。")
    lines += ["", "## 2. 从全库改为类内，哪些样本改变判决？", "",
              "配对写作目标方法减基线。仅统计原预测为 Normal 的样本。"
              "先保留全库阈值，换成类内距离，再换成实际类内阈值。两步变化之和等于放行净变化。"
              "负数为少放行，中间步骤仅用于诊断，没有重新校准。"
              "反向分解及真实正常流量代价见 transitions.csv。"]
    for pop, title in (("unknown", "未知攻击"), ("known_attack", "已知攻击")):
        lines += ["", "### "+title]
        md(lines, ["任务", "设置", "配对", "原放行", "仅换距离后", "最终放行", "距离步差", "阈值步差",
                   "放行转拒识", "拒识转放行", "净变化"],
           [[r[k] for k in ("family", "setting", "contrast", "base_pass", "score_only_pass", "target_pass",
                            "score_first_delta", "threshold_second_delta", "pass_to_reject",
                            "reject_to_pass", "net_pass")] for r in tables["transitions"]
            if r["population"] == pop and r["contrast"] in ("G2-G1", "M2-G3")])
    lines += ["", "### 原工作点下，哪些已知攻击被误预测为 Normal？", "",
              "分母为分类器预测正常的该类攻击。四组放行数均为经过拒识模块后仍被正常放行的条数。"]
    md(lines, ["任务", "已知攻击", "分母", "明显增大", "G1", "G2", "G3", "M2"],
       [[r["family"], r["label"], r["n"], pct(r["larger_rate"]),
         *[r.get(m+"_pass", "—") for m in ("G1", "G2", "G3", "M2")]]
        for r in tables["attack_by_class"]])
    lines += ["", "## 3. 原工作点下的双向转移样本", "",
              "越过原阈值指全库距离不高于原阈值、类内距离高于原阈值。"
              "无样本时不计算比例。全部预算及已知攻击见 changed.csv。"]
    md(lines, ["任务", "配对", "方向", "条数", "近似相等", "明显增大", "增量中位数", "增量 P95", "越过原阈值"],
       [[r["family"], r["contrast"], "放行转拒识" if r["direction"] == "pass_to_reject" else "拒识转放行",
         r["n"], pct(r["close_rate"]), pct(r["larger_rate"]), fmt(r.get("delta_median")),
         fmt(r.get("delta_p95")), r["crossed_base"]]
        for r in tables["changed"] if r["setting"] == "main" and r["population"] == "unknown"])
    lines += ["", "## 4. 从全局阈值改为逐类阈值", "",
              "同一检索范围内比较。各组 q 独立选择，阈值变化包含选点变化。"
              "正确接纳只统计真类被正确分类且未拒识的记录。"]
    md(lines, ["任务", "配对", "真实类别", "分母", "全局阈值", "逐类阈值", "正确接纳前", "正确接纳后",
               "条数差", "CAR 差（百分点）"],
       [[r["family"], r["contrast"], r["label"], r["n"], fmt(r["global_radius"]), fmt(r["class_radius"]),
         r["correct_before"], r["correct_after"], r["correct_delta"], f"{r['car_delta_pp']:+.4f}"]
        for r in tables["class_effects"] if r["setting"] == "main"])
    lines += ["", "## 5. 五档预算下 M2 相对 G2 的正确接纳条数变化"]
    labels = list(dict.fromkeys(r["label"] for r in tables["thresholds"]))
    grouped = {}
    for r in tables["class_effects"]:
        if r["setting"] != "main" and r["contrast"] == "M2-G2":
            grouped.setdefault((r["family"], r["setting"]), {})[r["label"]] = r["correct_delta"]
    md(lines, ["任务", "设置", *labels, "合计"],
       [[*key, *[values.get(c, "—") for c in labels], sum(values.values())] for key, values in grouped.items()])
    lines += ["", "横线表示留出类别或缺少分母。五档复用同一批流量。"
              "距离和阈值的分解顺序会影响各步贡献，不能据此推断真实邻居组成或跨家族因果关系。",
              "", f"无可行点的方法与设置共 {len(tables['unavailable'])} 项。相关比较跳过。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
