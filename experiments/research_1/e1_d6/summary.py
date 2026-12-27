"""Report paired E1-D6 outcomes, including short Bot acceptance after rejection."""
import numpy as np

from ..e1.metrics import ratio
from ..e1.storage import read, table
from ..e1_d2.diagnostics import BOT, partitions

GROUP = {("A0", "B1+K2"): "G1", ("A6", "B1+K2"): "G2",
         ("A0", "B4+K5"): "G3", ("A6", "B4+K5"): "G4"}
SUBSETS = ("all", "no_train_overlap")
METRICS = ("krr", "correct_accept", "far", "car_Bot", "short_car", "min_car",
           "attack_pass", "urr", "unknown_as_attack", "unknown_pass")


def comparison(rows):
    changes = []
    for subset in SUBSETS:
        pair = {r["group"]: r for r in rows if r["subset"] == subset}
        for a, b in (("G1", "G2"), ("G3", "G4")):
            left, right = pair[a], pair[b]
            if left["status"] == right["status"] == "selected":
                delta = {k: 100*(right[k]-left[k]) for k in METRICS
                         if left[k] is not None and right[k] is not None}
                changes.append(dict(subset=subset, contrast=f"{b}−{a}", **delta))
    return changes


def summarize(path, out, fold, known_x):
    short = partitions(known_x, fold.names, read(fold.verified("preprocessor.json")),
                       fold.manifest["splits"]["known_test"]["missing_inputs"])["short"]
    rows, selections, candidates, classification = [], [], [], []
    for arm in ("A0", "A6"):
        source, test = out/"locked"/arm, out/"evaluation"/arm
        result = read(test/"results.json")
        classification.extend(result["classifications"])
        for dest, records in ((selections, read(source/"frozen.json")["selections"]),
                              (candidates, read(source/"candidates.json"))):
            dest.extend(dict(group=GROUP[arm, r["rule"]], arm=arm, **r) for r in records)
        with np.load(test/"known_test_decisions.npz", allow_pickle=False) as saved:
            bot = short & (saved["y"] == BOT)
            for row in result["rows"]:
                row["group"] = GROUP[arm, row["rule"]]
                if row["status"] == "selected":
                    mask = bot if row["subset"] == "all" else bot & ~saved["overlap_train_after"]
                    final = saved["out_"+row["rule"].replace("+", "_")][mask]
                    row.update(short_n=len(final), short_correct=int((final == BOT).sum()),
                               short_car=ratio((final == BOT).sum(), len(final)),
                               short_pass=int((final == 0).sum()), short_rejected=int((final == -1).sum()))
                rows.append(row)
    rows.sort(key=lambda r: (r["subset"], r["group"]))
    changes = comparison(rows)
    for name, items in (("metrics", rows), ("selection", selections), ("candidates", candidates),
                        ("classification", classification), ("delta_pp", changes)):
        table(path/(name+".csv"), items)

    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    lines = ["# E1-D6 · DoS / seed 42 · A6 采样对照", "",
             "G1、G3 复用原 C4，G2、G4 复用 A6。选点只使用已知验证集。DoS/42 已用于开发诊断。",
             "G2−G1 衡量相同校准规则下采样策略的影响，G4 展示完整方案。无可行解的组不计算测试指标。"]
    for subset, title in zip(SUBSETS, ("全量测试", "排除与训练集变换后重合的记录")):
        part = [r for r in rows if r["subset"] == subset]
        lines += ["", "## "+title, "",
                  "| 组 | 采样 | 规则 | q | 已知保留 | 正常总误报 | Bot 正确接纳 | 短流 Bot 命中 | 最低攻击正确接纳 | 限制类别 |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
        for r in part:
            hit = f"{r['short_correct']}/{r['short_n']}" if r["status"] == "selected" else "—"
            cells = [r["group"], r["arm"], r["rule"], str(r["q"] or r["status"]),
                     pct(r.get("krr")), pct(r.get("far")), pct(r.get("car_Bot")), hit,
                     pct(r.get("min_car")), r.get("limiting_class") or "—"]
            lines.append("| "+" | ".join(cells)+" |")
        lines += ["", "| 组 | 已知数量 | DoS 数量 | DoS 拒识 | DoS 误认为已知攻击 | DoS 正常放行 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in part:
            cells = [r["group"], str(r.get("known_n", "—")), str(r.get("unknown_n", "—"))]
            cells += [pct(r.get(k)) for k in ("urr", "unknown_as_attack", "unknown_pass")]
            lines.append("| "+" | ".join(cells)+" |")
        for d in changes:
            if d["subset"] == subset:
                lines += ["", d["contrast"]+"（百分点） "+ "，".join(
                    f"{label} {d[k]:+.3f}" for k, label in
                    (("urr", "DoS 拒识"), ("unknown_pass", "DoS 正常放行"),
                     ("far", "正常总误报"), ("car_Bot", "Bot 正确接纳")) if k in d)]
    lines += ["", "## 校准未通过的组", ""]
    lines += [f"- {s['group']} {s['status']} — {s['reason']}" for s in selections if s["reason"]] or ["无"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
