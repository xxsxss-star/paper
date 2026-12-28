"""Frozen E8-A replay for Brute Force and DDoS holdouts. CPU and NumPy only."""
import argparse
import os
from pathlib import Path

import numpy as np

from common.checksums import sha256
from ..e1.storage import read, stage, table, write
from . import archive as ar, report, run

LABELS = {"Brute Force": ("FTP-Patator", "SSH-Patator"), "DDoS": ("DDoS",)}


def crossing(data, mask, row):
    """Separate larger distances from actual flips, retaining raw boundary comparisons."""
    x, y = data["all"][mask], data["local"][mask]
    larger = y*y-x*x > run.TOL
    counts = dict(larger=int(larger.sum()), smaller=int((x*x-y*y > run.TOL).sum()))
    for prefix, t, delta in (("base", row["base_radius"], "score_first_delta"),
                             ("target", row["target_radius"], "score_second_delta")):
        cross = (x <= t) & (y > t)
        reverse = (x > t) & (y <= t)
        ar.require(int(reverse.sum())-int(cross.sum()) == row[delta], "Boundary imbalance")
        counts.update({prefix+"_cross": int(cross.sum()), prefix+"_reverse": int(reverse.sum()),
                       prefix+"_larger_cross": int((larger & cross).sum()),
                       prefix+"_larger_no_cross": int((larger & ~cross).sum()),
                       prefix+"_larger_still_pass": int((larger & (x <= t) & (y <= t)).sum()),
                       prefix+"_larger_still_reject": int((larger & (x > t) & (y > t)).sum())})
    return counts


def diagnostics(settings, meta, family):
    labels = LABELS[family]
    tables = {k: [] for k in ("distances", "transitions", "changed", "thresholds",
                              "class_effects", "attack_by_class", "unavailable", "crossings")}
    run.analyze(family, settings, tables)
    ar.require(set(meta["subtypes"]) == set(meta["omitted"]) == set(labels)
               and len(set(meta["subtypes"].values())) == len(labels), f"Invalid subtypes for {family}")
    for label, _, known, unknown, cfg, ko, uo in settings:
        pred = unknown["pred"] == 0
        groups = {"unknown": (unknown, pred, uo),
                  "known_attack": (known, (known["y"] > 0) & (known["pred"] == 0), ko),
                  "normal": (known, (known["y"] == 0) & (known["pred"] == 0), ko)}
        for name in labels:
            sub = unknown["subtype_id"] == meta["subtypes"][name]
            ar.require(sub.sum() == meta["omitted"][name] > 0, f"Bad denominator: {name}")
            if len(labels) == 1:
                continue  # Single subtype already covered by the unknown group.
            groups[name] = (unknown, pred & sub, uo)
            if label == "main":
                for suffix, mask in (("_all", sub), ("_pred_normal", sub & pred)):
                    tables["distances"].append(dict(family=family, population=name+suffix,
                                                     **run.stats(unknown, mask)))
        ar.require(sum(meta["omitted"].values()) == len(pred), "Unexpected unknown subtype")
        for base, target in run.PAIRS[:2]:
            if base not in cfg or target not in cfg:
                continue
            rows = {}
            for pop, (data, mask, outs) in groups.items():
                row = run.bridge(data, mask, base, target, cfg, outs)
                item = dict(family=family, setting=label, contrast=target+"-"+base,
                            population=pop, **row, **crossing(data, mask, row))
                item["offset_distance_first"] = min(max(-row["score_first_delta"], 0),
                                                    max(row["threshold_second_delta"], 0))
                item["offset_threshold_first"] = min(max(-row["score_second_delta"], 0),
                                                     max(row["threshold_first_delta"], 0))
                ar.require(row["threshold_first_delta"]+row["score_second_delta"] == row["net_pass"],
                           "Reversed path mismatch")
                rows[pop] = item
                tables["crossings"].append(item)
            for key, value in rows["unknown"].items():
                if len(labels) > 1 and isinstance(value, int) and not key.startswith("offset_"):
                    ar.require(sum(rows[n][key] for n in labels) == value, "Subtype sum: "+key)
    return tables


def publish(folder, tables, seed, family):
    labels = LABELS[family] if len(LABELS[family]) > 1 else ()
    note = "FTP 与 SSH 使用同一模型和阈值。" if labels else "DDoS 完整留出，DoS 保留为已知类。"
    lines = [f"# E8-A · {family} / {seed}", "",
             "沿用 E8 冻结工作点。main 为原 K2，其余为验证 FAR 上限。"+note,
             "", "## 1. 预测为 Normal 的样本", "",
             "明显增大指类内与全库平方距离之差超过 1e−12。判决按原始距离比较。"]
    report.md(lines, ["组别", "分母", "近似相等", "明显增大数", "明显增大率", "反向超差"],
              [[r["population"], r["n"], report.pct(r["close_rate"]), r["larger_n"],
                report.pct(r["larger_rate"]), r["smaller_n"]] for r in tables["distances"]
               if r["population"] in ("unknown_pred_normal", "Normal_as_normal", "attack_as_normal",
                                      *(s+"_pred_normal" for s in labels))])
    lines += ["", "## 2. 双向重放与越界", "",
              "差值为放行条数，负数表示少放行。真实正常组的负数表示增加误报。"
              "越界指固定全库原阈值，距离从通过变为拒识。增大未越界包括仍通过和仍拒识，明细见 crossings.csv。"
              "先距离与后阈值之和、先阈值与后距离之和均等于净差。"]
    for pop, title in (("unknown", family+" 合计"), *[(s, s) for s in labels],
                       ("known_attack", "误分类已知攻击"), ("normal", "真实正常流量")):
        lines += ["", "### "+title]
        keys = ("setting", "contrast", "n", "base_pass", "base_cross", "base_larger_no_cross",
                "score_first_delta", "threshold_second_delta", "threshold_first_delta",
                "score_second_delta", "target_pass", "net_pass")
        report.md(lines, ["设置", "配对", "分母", "原放行", "越界", "增大未越界", "先距离",
                          "后阈值", "先阈值", "后距离", "最终放行", "净差"],
                  [[r[k] for k in keys] for r in tables["crossings"] if r["population"] == pop])
    lines += ["", "## 3. 距离减少放行、阈值增加放行的配对", "",
              "抵消量取两步反向净变化的较小绝对值，单位为条。两种顺序分别计算，不表示同一批样本。"]
    offsets = [[r["population"], r["setting"], r["contrast"], r["offset_distance_first"],
                r["offset_threshold_first"]] for r in tables["crossings"]
               if r["offset_distance_first"] or r["offset_threshold_first"]]
    if offsets:
        report.md(lines, ["样本组", "设置", "配对", "先距离抵消量", "先阈值抵消量"], offsets)
    else:
        lines += ["", "可行配对中未观察到该方向的抵消。"]
    lines += ["", "## 4. 逐类阈值下已知类正确接纳条数变化"]
    groups = {}
    for r in tables["class_effects"]:
        groups.setdefault((r["setting"], r["contrast"]), {})[r["label"]] = r["correct_delta"]
    classes = [c for c in ar.FAMILIES if c != family]
    report.md(lines, ["设置", "配对", *classes, "总差"],
              [[*key, *[v[c] for c in classes], sum(v.values())] for key, v in groups.items()])
    lines += ["", f"不可行方法与设置共 {len(tables['unavailable'])} 项，相关配对跳过。"
              "六个设置共用测试样本，距离相等不能确定邻居标签。"]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(root, output, seed, family):
    ar.require(not output.resolve().is_relative_to(root.resolve()), "Use independent output")
    settings = list(ar.settings(root, family, seed=seed))
    meta = read(root/"fit/C4/complete.json")["key"]
    tables = diagnostics(settings, meta, family)
    key = dict(evaluation=ar.digest(root/"evaluation"), seed=seed, root=str(root.resolve()),
               numpy=np.__version__, code={Path(f).name: sha256(Path(f))
               for f in (__file__, ar.__file__, run.__file__, report.__file__)})

    def save(folder):
        for name, rows in tables.items():
            if rows:
                table(folder/(name+".csv"), rows)
        write(folder/"sources.json", key)
        publish(folder, tables, seed, family)

    stage(output, key, save)
    print("E8-A complete:", output/"report.md")


def main(family):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 17, 2026), default=42)
    parser.add_argument("--e8", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    slug = family.lower().replace(" ", "_")
    name = f"{slug}/seed_{args.seed}"
    execute(args.e8 or run.ROOT/"e8_68d"/name, args.output or run.ROOT/"e8_a_68d"/name, args.seed, family)
