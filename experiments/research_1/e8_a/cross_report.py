"""Render the same counts used by the CSV export, without a plotting dependency."""
from .report import fmt, md, pct


def plot(path, tables):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 850">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#21374c">',
           '<text x="30" y="25">Normal validation percentile vs. cumulative fraction of predicted-Normal flows</text>',
           '<text x="30" y="50" fill="#00766a">Normal test</text>',
           '<text x="170" y="50" fill="#ae3828">PortScan</text>',
           '<text x="300" y="50" fill="#514bb0">PortScan predicted Normal in all splits</text>',
           '<text x="645" y="50">K1 / K2 in red · FAR budgets in grey</text>']
    for i, seed in enumerate((42, 17, 2026)):
        top = 90+255*i
        svg.append(f'<text x="12" y="{top+86}">{seed}</text>')
        for left, start in ((90, 0), (550, .95)):
            def xpos(q):
                return left+380*(q-start)/(1-start)

            for k in range(6):
                y = top+180-36*k
                q = start+(1-start)*k/5
                svg.extend([f'<path d="M{left} {y}h380" stroke="#dee6e9"/>',
                            f'<text x="{left-35}" y="{y+5}">{20*k}%</text>',
                            f'<text x="{xpos(q)-10}" y="{top+201}">{100*q:.0f}</text>'])
            for r in tables["bands"]:
                if r["seed"] == seed and r["population"] == "Normal" and r["rank"] >= start:
                    color = "#ae3828" if r["setting"].startswith("K") else "#9eacbc"
                    svg.append(f'<path d="M{xpos(r["rank"])} {top}v180" stroke="{color}" stroke-dasharray="4 3"/>')
            for name, color in (("Normal", "#00766a"), ("PortScan", "#ae3828"), ("common", "#514bb0")):
                points = " ".join(f'{xpos(r["rank"]):.2f},{top+180*(1-r["fraction"]):.2f}'
                                  for r in tables["cdf"] if r["seed"] == seed and r["population"] == name
                                  and r["rank"] >= start and r["n"])
                dash = 'stroke-dasharray="5 4"' if name == "common" else ""
                svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
    (path/"cdf.svg").write_text("\n".join(svg+["</g></svg>"]), encoding="utf-8")


def publish(path, t, eps):
    lines = ["# E8-A · PortScan 三次划分与跨划分诊断", "",
             "事后重放。main 沿用原 K2，百分数表示验证 FAR 上限。各划分复用同一批未知样本。", "",
             "## M2 冻结工作点", "", "末四列为全部 PortScan 的判决统计。K1 仅用于校准对照。"]
    md(lines, ["划分", "设置", "q", "Normal 半径", "测试 FAR", "测试 KRR", "拒识", "拒识率", "误认攻击", "放行"],
       [[r["seed"], r["setting"], r["q"], fmt(r["radius"]), pct(r["far"]), pct(r["krr"]),
         r["reject_n"], pct(r["reject_rate"]), r["attack_n"], r["pass_n"]] for r in t["operating"]])
    lines += ["", "## 1. 类内距离与阈值的贡献", "",
             "只看原预测 Normal 的流量。明显增大指平方距离增量超过 1e−12。"]
    md(lines, ["划分", "组别", "条数", "近似相等", "明显增大", "反向超差"],
       [[r["seed"], r["population"], r["n"], pct(r["close_rate"]), pct(r["larger_rate"]), r["smaller_n"]]
        for r in t["distances"] if r["population"] in ("unknown_pred_normal", "attack_as_normal", "Normal_as_normal")])
    for pop, title in (("unknown", "PortScan"), ("known_attack", "已知攻击")):
        lines += ["", "### "+title, "", "放行条数变化，负值表示少放行。两种顺序的分步差各自加总为净差。"]
        cols = "seed setting contrast base_pass score_first_delta threshold_second_delta threshold_first_delta score_second_delta net_pass".split()
        md(lines, ["划分", "设置", "配对", "原放行", "先距离", "后阈值", "先阈值", "后距离", "净差"],
           [[r[k] for k in cols] for r in t["transitions"]
            if r["population"] == pop and r["contrast"] in ("G2-G1", "M2-G3")])
    lines += ["", "## 2. 同一条 PortScan 的 M2 去向", "",
              "行是原划分，后三列是 2026。attack 表示误认已知攻击。预测变化子集和各预算见 matrix.csv。"]
    md(lines, ["原划分", "原去向", "拒识", "正常放行", "误认攻击"],
       [[r[k] for k in ("seed", "origin", "reject", "pass", "attack")] for r in t["matrix"]
        if r["setting"] == "main" and r["subset"] == "all"])
    lines += ["", "lost 表示拒识转放行，recovered 表示放行转拒识。分位变化按 2026 减原划分计算，仅限三次均预测 Normal 的交集。"]
    md(lines, ["划分", "组别", "条数", "预测改变", "交集", "分位变化中位数（百分点）", "分位下降", "分位上升"],
       [[r["seed"], r["subset"], r["n"], r["changed_pred"], r["common_n"], fmt(r["median_shift_pp"]),
         r["lower_rank"], r["higher_rank"]] for r in t["shifts"]])
    lines += ["", "## 3. 各自 Normal 验证分布中的位置", "",
              "仅统计预测 Normal 的真实正常、PortScan 及三次共同预测正常的 PortScan。按半径升序列出，区间为左开右闭。首行从最小距离起。判决使用原距离，分位仅用于跨模型描述。", "",
              "![经验累积分布与局部放大](cdf.svg)"]
    md(lines, ["划分", "组别", "分母", "设置", "q", "半径", "经验分位", "放行", "上界间新增", "K1至K2"],
       [[r["seed"], r["population"], r["n"], r["setting"], r["q"], fmt(r["radius"]), pct(r["rank"]),
         r["pass_n"], r["interval_n"], r["k1_to_k2_n"]] for r in t["bands"]])
    lines += ["", "## 4. 训练特征重合与来源集中度", "",
              f"raw 为清洗后、变换前重合。变换后分为完全重合、近重复（最大坐标差在 (0, {eps}]）和其余。各组保留在原分母中。"]
    md(lines, ["划分", "组别", "条数", "放行", "拒识"],
       [list(r.values()) for r in t["overlap"]])
    lines += ["", "按变换前特征组统计，前 1 和前 10 列为转移最集中的特征组覆盖的流量数。"]
    md(lines, ["原划分", "目标", "方向", "流量数", "不同组数", "前 1", "前 10"],
       [list(r.values()) for r in t["concentration"]])
    for seed in (42, 17):
        rows = [r for r in t["sources"] if r["seed"] == seed]
        n = sum(r["lost"] for r in rows)
        lines += ["", f"### {seed} → 2026 拒识转放行最多的原文件行段"]
        md(lines, ["文件", "万行段起点", "PortScan 数", "拒识转放行", "占全部此类转移", "放行转拒识"],
           [[r["file"], r["first_row"], r["n"], r["lost"], pct(r["lost"]/n if n else None), r["recovered"]]
            for r in sorted(rows, key=lambda r: -r["lost"])[:5]])
    lines += ["", "各组重合与转移见 by_overlap.csv。来源行段仅用于定位集中现象。划分同时改变训练库、表征和校准样本，不能据此单独归因。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    plot(path, t)
