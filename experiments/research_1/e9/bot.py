"""E9 Bot audit using only frozen per-fold samples.csv files."""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common.checksums import sha256
from ..e1.storage import stage, table, write
from ..e8_a.archive import require
from ..e8_a.report import md

ROOT = Path(__file__).resolve().parents[3]/"outputs/research_1"
FAMILIES = {"portscan": "PortScan", "brute_force": "Brute Force", "ddos": "DDoS"}
SEEDS = (42, 17, 2026)
SETTINGS = ("main", "1.0%", "1.5%", "2.0%", "2.5%", "3.0%")
OUTCOMES = ("both_pass", "m2_only", "m0_only", "both_alert")
BLOCK = 10000


def flag(value):
    require(value in ("True", "False"), f"Invalid overlap flag: {value!r}")
    return value == "True"


def load(path, family, seed):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        extras = {"file", "near", "raw_overlap"}
        fields = set(reader.fieldnames or ())
        full = extras <= fields
        require(full or not extras.intersection(fields), "Incomplete overlap fields")
        for r in reader:
            require((r["family"], int(r["seed"])) == (family, seed), "Wrong family/seed")
            setting = r["setting"]
            ident = int(r["file_id"]), int(r["source_row"])
            require(setting in SETTINGS and 0 <= ident[0] < 8 and ident[1] > 0, "Invalid source/setting")
            require(ident not in groups[setting], f"Duplicate {setting}/{ident}")
            r["exact"] = flag(r["exact"])
            if full:
                r["near"], r["raw_overlap"] = flag(r["near"]), flag(r["raw_overlap"])
                require(not (r["near"] and r["exact"]), "Exact and near must be disjoint")
            passed = []
            for m in ("M0", "M2"):
                d, radius, margin, rank = (float(r[m+"_"+k]) for k in
                                           ("distance", "radius", "margin", "percentile"))
                require(0 <= rank <= 1 and 0 <= d < math.inf and 0 <= radius < math.inf and
                        math.isclose(d-radius, margin, abs_tol=1e-12), "Bad distance, margin or rank")
                passed.append(d <= radius)
            a, b = passed
            expected = ("both_pass" if a else "m2_only") if b else ("m0_only" if a else "both_alert")
            require(r["outcome"] == expected, f"Inconsistent verdict {setting}/{ident}")
            groups[setting][ident] = r
    require("main" in groups, "Missing main setting")
    for setting, rows in groups.items():
        require(rows.keys() == groups["main"].keys(), f"Source mismatch: {setting}")
        for ident, r in rows.items():
            original = groups["main"][ident]
            require(all(r[k] == original[k] for k in r if k not in
                        ("setting", "outcome", "M0_radius", "M2_radius", "M0_margin", "M2_margin")),
                    f"Changed frozen values: {setting}/{ident}")
    return groups, full


def fraction(a, b):
    return a/b if b else None


def profile(rows, full):
    n = len(rows)
    exact = sum(r["exact"] for r in rows)
    near = sum(r["near"] for r in rows) if full else None
    result = dict(n=n, exact=exact, exact_rate=fraction(exact, n),
                  raw_overlap=sum(r["raw_overlap"] for r in rows) if full else None,
                  near=near, near_rate=fraction(near, n) if full else None,
                  clean=n-exact-near if full else None)
    for m in ("M0", "M2"):
        for measure in ("distance", "margin", "percentile"):
            k = m+"_"+measure
            values = [float(r[k]) for r in rows]
            q = np.quantile(values, [.25, .5, .75]) if n else (None, None, None)
            for suffix, value in zip(("_p25", "_median", "_p75"), q):
                result[k+suffix] = value
    return result


def sources(rows, context, output):
    """Compare the same source blocks among additions and all misclassified Bot."""
    for scale in ("file", "block"):
        counts, added, names = Counter(), Counter(), {}
        for r in rows:
            fid = int(r["file_id"])
            start = (int(r["source_row"])-1)//BLOCK*BLOCK+1 if scale == "block" else 0
            names[fid] = r.get("file", "")
            counts[fid, start] += 1
            if r["outcome"] == "m2_only":
                added[fid, start] += 1
        total = sum(added.values())
        order = sorted(counts, key=lambda k: (-added[k], k))
        for rank, key in enumerate(order, 1):
            fid, start = key
            output.append(dict(**context, scale=scale, rank=rank, file_id=fid, file=names[fid],
                               first_row=start or None, last_row=start+BLOCK-1 if start else None,
                               predicted_normal=counts[key], added=added[key],
                               added_share=fraction(added[key], total),
                               population_share=fraction(counts[key], len(rows)),
                               added_rate=added[key]/counts[key]))
        if scale == "block":
            return dict(files=len(names), added_files=len({k[0] for k in added}),
                        blocks=len(counts), added_blocks=len(added),
                        top1_share=fraction(sum(added[k] for k in order[:1]), total),
                        top5_share=fraction(sum(added[k] for k in order[:5]), total),
                        top5_population_share=fraction(sum(counts[k] for k in order[:5] if added[k]), len(rows))
                        if total else None)


def summarize(groups, full, family, seed, tables):
    for setting in SETTINGS:
        ctx = dict(family=family, seed=seed, setting=setting)
        if setting not in groups:
            tables["counts"].append(dict(**ctx, status="missing"))
            continue
        rows = list(groups[setting].values())
        bot = [r for r in rows if r["label"] == "Bot"]
        subsets = {name: [r for r in bot if r["outcome"] == name] for name in OUTCOMES}
        added = subsets["m2_only"]
        n = sum(r["outcome"] == "m2_only" for r in rows)
        old = len(subsets["both_pass"])+len(subsets["m0_only"])
        new = len(subsets["both_pass"])+len(added)
        block = sources(bot, ctx, tables["sources"])
        tables["counts"].append(dict(**ctx, status="ok", predicted_normal=len(bot),
            **{k: len(v) for k, v in subsets.items()}, all_added=n, bot_share=fraction(len(added), n),
            m0_pass=old, m2_pass=new, net=new-old, m0_conditional=fraction(old, len(bot)),
            m2_conditional=fraction(new, len(bot)), **block))
        if full:
            subsets["m2_only_clean"] = [r for r in added if not r["exact"] and not r["near"]]
        for name, subset in subsets.items():
            tables["profiles"].append(dict(**ctx, outcome=name, **profile(subset, full)))


def pct(v):
    return "—" if v is None else f"{v:.2%}"


def publish(folder, tables, key):
    write(folder/"inputs.json", key)
    for name, rows in tables.items():
        if rows:
            table(folder/(name+".csv"), rows)
    main = [r for r in tables["counts"] if r["setting"] == "main"]
    additions = [r for r in tables["profiles"] if r["setting"] == "main" and r["outcome"] == "m2_only"]
    lines = ["# E9 · Bot 新增漏放专项统计", "",
             "原 K2，按折列示。新增为仅 M2 放行，找回为仅 M0 放行。条件放行率只以原预测正常的 Bot 为分母。"
             "新增占比以本折全部类别新增漏放为分母。各折和预算复用样本，不累加。", "",
             "## 1. Bot 转移与条件放行"]
    md(lines, ["留出", "划分", "预测正常", "均放行", "新增", "找回", "均告警", "净差",
               "全部新增", "Bot 占比", "M0 → M2 条件放行率"],
       [[r[k] for k in ("family", "seed", "predicted_normal", "both_pass", "m2_only", "m0_only",
                         "both_alert", "net", "all_added")]+[pct(r["bot_share"]),
         pct(r["m0_conditional"])+" → "+pct(r["m2_conditional"])] for r in main])
    lines += ["", "## 2. 仅 M2 放行的 Bot", "",
              "分位为在各自真实 Normal 验证距离分布中的位置。余量为距离减阈值，正值拒识。"
              "完全重合与近重复按本折变换后 68 维特征对整个训练库统计。横线表示无数据或分母为零。"]
    def med(r, method):
        v = r[method+"_margin_median"]
        return "—" if v is None else f"{v:.6g}"
    md(lines, ["留出", "划分", "新增", "M0 分位中位数", "M2 分位中位数", "M0 余量中位数",
               "M2 余量中位数", "完全重合", "近重复", "近重复率", "排除两者后"],
       [[r["family"], r["seed"], r["n"], pct(r["M0_percentile_median"]),
         pct(r["M2_percentile_median"]), med(r, "M0"), med(r, "M2"), r["exact"],
         r["near"] if r["near"] is not None else "—", pct(r["near_rate"]),
         r["clean"] if r["clean"] is not None else "—"] for r in additions])
    lines += ["", "## 3. 来源集中度", "",
              "每个文件从第 1 行起每万行分段。按新增数降序取最多五个有新增的段，"
              "同时列出相同段在所有原预测正常 Bot 中的占比。文件行号仅用于定位。"]
    md(lines, ["留出", "划分", "新增来源文件数", "新增来源段数", "最大段占比", "前五段占比", "同段背景占比"],
       [[r["family"], r["seed"], r["added_files"], r["added_blocks"], pct(r["top1_share"]),
         pct(r["top5_share"]), pct(r["top5_population_share"])] for r in main])
    lines += ["", "## 4. 五档验证 FAR 上限下的 Bot 净增漏放", "",
              "下表按 M2 减 M0 计，横线代表输入未提供该配对。完整明细见 counts.csv、profiles.csv 与 sources.csv。"]
    md(lines, ["留出", "划分", *SETTINGS[1:]],
       [[r["family"], r["seed"], *[s.get("net", "—") for s in tables["counts"]
         if s["family"] == r["family"] and s["seed"] == r["seed"] and s["setting"] != "main"]]
        for r in main])
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(root, output):
    require(not output.resolve().is_relative_to(root.resolve()), "Use an independent output directory")
    tables = dict(counts=[], profiles=[], sources=[])
    key = dict(code=sha256(Path(__file__)), numpy=np.__version__, inputs={})
    for slug, family in FAMILIES.items():
        for seed in SEEDS:
            path = root/slug/f"seed_{seed}"/"samples.csv"
            print("Reading", path, flush=True)
            key["inputs"][str(path.resolve())] = sha256(path)
            groups, full = load(path, family, seed)
            summarize(groups, full, family, seed, tables)
    stage(output, key, lambda folder: publish(folder, tables, key))
    print("Bot audit complete:", output/"report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"e9_68d")
    parser.add_argument("--output", type=Path, default=ROOT/"e9_bot_68d"/"summary")
    args = parser.parse_args()
    os.umask(0o077)
    execute(args.root, args.output)


if __name__ == "__main__":
    main()
