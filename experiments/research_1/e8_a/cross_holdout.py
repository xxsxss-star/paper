"""Pair frozen E8 Brute Force and DDoS decisions across three split seeds."""
import argparse
from itertools import combinations
import os
from pathlib import Path

import numpy as np
import scipy

from common.checksums import sha256
from ..e1.storage import read, stage, table, write
from . import archive as ar, cross, holdout, report, run
from .archive import require

FAMILIES = {"brute_force": "Brute Force", "ddos": "DDoS"}
EPS = 1e-4


def features(path, family, seed, u, workers):
    hashes = read(path/"complete.json")["sha256"]

    def checked(name):
        require(sha256(path/name) == hashes[name], f"E0 mismatch: {path/name}")
        return path/name

    manifest = read(checked("split_manifest.json"))
    require((manifest["holdout"], manifest["seed"], manifest["feature_count"]) ==
            (family, seed, 68), "Wrong E0 split")
    with np.load(checked("unknown_test.npz")) as z:
        for k in ("y", "file_id", "source_row", "subtype_id"):
            require(np.array_equal(z[k], u[k]), "E0/E8 mismatch: "+k)
        x, groups = z["X"], z["group"]
        raw, exact = z["overlap_train"], z["overlap_train_after"]
    with np.load(checked("train.npz")) as z:
        train = z["X"]
        require(np.array_equal(np.isin(groups, z["group"]), raw), "Raw overlap mismatch")
    require(x.shape == (len(groups), 68) and train.shape == (manifest["splits"]["train"]["rows"], 68),
            "Wrong E0 shape")
    dist = cross.near_train(train, x, EPS, workers)
    require(np.array_equal(dist == 0, exact), "Transformed overlap mismatch")
    return manifest["files"], dict(group=groups, raw=raw, exact=exact, near=(dist > 0) & (dist <= EPS))


def load(root, path, seed, family, tables, workers):
    settings = list(ar.settings(root, family, seed=seed))
    _, classes, known, u, _, _, _ = settings[0]
    require("M0_out" in u["stored"], f"{family}/{seed}: missing M0 K2 decision")
    meta = read(root/"fit/C4/complete.json")["key"]
    diag = holdout.diagnostics(settings, meta, family)
    tables["crossings"].extend(dict(seed=seed, **r) for r in diag["crossings"])
    require("policy_M2_K1_out" in u["stored"] and all(set(s[4]) == set(ar.METHODS) for s in settings),
            f"{family}/{seed}: incomplete E8 calibration or budget points")
    ref, points = cross.boundaries(root, known, u, settings)
    files, d = features(path, family, seed, u, workers)
    normal = u["pred"] == 0
    d.update(ids=u["id"], pred=u["pred"], subtype=u["subtype_id"],
             rank=np.where(normal, cross.percentile(ref, u["local"]), np.nan),
             margin=np.where(normal, u["local"]-points["K2"][1], np.nan),
             M0=u["stored"]["M0_out"], K1=u["stored"]["policy_M2_K1_out"])
    require(np.all((d["M0"] == -1) | (d["M0"] == d["pred"])), "Invalid M0 decision")
    for label, _, _, _, _, _, outs in settings:
        d[label] = outs["M2"]
    for name, index in meta["subtypes"].items():
        mask = d["subtype"] == index
        ctx = dict(seed=seed, subtype=name)
        cross.distribution(tables, seed, name, u["local"][mask & normal], ref, points)
        for j, c in enumerate(classes):
            m = mask & (d["pred"] == j)
            tables["predictions"].append(dict(**ctx, prediction=c, n=int(m.sum()),
                M0_accepted=int((m & (d["M0"] == j)).sum()), M2_accepted=int((m & (d["main"] == j)).sum())))
        for label, (q, radius) in points.items():
            out = d["main" if label == "K2" else label]
            require(np.array_equal(out == 0, normal & (u["local"] <= radius)), "Pass mismatch")
            for subset, keep in (("all", mask), ("neither", mask & ~(d["exact"] | d["near"]))):
                tables["operating"].append(dict(**ctx, setting=label, subset=subset, q=q,
                    radius=radius, n=int(keep.sum()), pred_normal=int((keep & normal).sum()),
                    reject_n=int((keep & (out < 0)).sum()), attack_n=int((keep & (out > 0)).sum()),
                    pass_n=int((keep & (out == 0)).sum())))
    order = np.argsort(d["ids"])
    return (files, meta["subtypes"]), {k: v[order] for k, v in d.items()}


def median_pp(v):
    return float(100*np.median(v)) if len(v) else None


def pair(a, b, mask, ctx, tables, files):
    same = a["pred"] == b["pred"]
    both = (a["pred"] == 0) & (b["pred"] == 0)
    clean = ~(a["near"] | a["exact"] | b["near"] | b["exact"])
    for setting in ("main", "K1", *[f"{v:.1%}" for v in ar.BUDGETS]):
        x, y = a[setting], b[setting]
        codes = (np.sign(x).astype(int)+1)*3 + np.sign(y).astype(int)+1
        for label, m in (("all", mask), ("changed", mask & ~same), ("same", mask & same),
                         ("both_normal", mask & both), ("neither_in_either", mask & clean)):
            counts = np.bincount(codes[m], minlength=9).reshape(3, 3)
            for i, src in enumerate(cross.OUTCOMES):
                tables["matrix"].append(dict(**ctx, setting=setting, subset=label, origin=src,
                                              **dict(zip(cross.OUTCOMES, counts[i]))))
        delta = (y == 0).astype(int)-(x == 0).astype(int)
        net = int(delta[mask].sum())
        change = int(delta[mask & ~same].sum())
        stable = int(delta[mask & both].sum())
        require(net == change+stable, "Unexplained pass delta")
        tables["decomposition"].append(dict(**ctx, setting=setting, n=int(mask.sum()),
            pred_changed=int((mask & ~same).sum()), both_normal=int((mask & both).sum()),
            added=int((mask & (delta > 0)).sum()), recovered=int((mask & (delta < 0)).sum()),
            net=net, changed_net=change, both_normal_net=stable,
            clean_n=int((mask & clean).sum()), clean_net=int(delta[mask & clean].sum())))
        for label, sub in (("both_normal", both), ("added", delta > 0), ("recovered", delta < 0)):
            m = mask & sub & both
            r, s = a["rank"][m], b["rank"][m]
            tables["shifts"].append(dict(**ctx, setting=setting, subset=label, n=len(r),
                from_pct=median_pp(r), to_pct=median_pp(s), median_shift_pp=median_pp(s-r),
                lower=int((s < r).sum()), higher=int((s > r).sum())))

    # Main K2 only. Count every pass flip, including attack <-> pass.
    ids = a["ids"]
    blocks = (ids >> 32)*1000000 + ((ids & 0xffffffff)-1)//10000
    unique, inv = np.unique(blocks[mask], return_inverse=True)
    inv = inv.reshape(-1)
    background = np.bincount(inv)
    for direction, event in (("added", (a["main"] != 0) & (b["main"] == 0)),
                             ("recovered", (a["main"] == 0) & (b["main"] != 0))):
        counts = np.bincount(inv[event[mask]], minlength=len(unique))
        top = np.argsort(-counts, kind="stable")[:min(5, np.count_nonzero(counts))]
        _, groups = np.unique(a["group"][mask & event], return_counts=True)
        tables["concentration"].append(dict(**ctx, direction=direction, n=int(counts.sum()),
            total=int(mask.sum()), top5=int(counts[top].sum()), background=int(background[top].sum()),
            unique_groups=len(groups), top10_groups=int(np.sort(groups)[-10:].sum())))
        for block, n, count in zip(unique, background, counts):
            fi, index = divmod(int(block), 1000000)
            tables["sources"].append(dict(**ctx, direction=direction, file=files[fi],
                first_row=index*10000+1, n=int(n), flips=int(count)))


def compare(folds, meta, tables):
    files, subtypes = meta
    base = folds[42]
    base_keys = ("ids", "group", "subtype")
    details = {k: base[k] for k in base_keys}
    for seed, d in folds.items():
        for k in base_keys:
            require(np.array_equal(base[k], d[k]), f"Cross-split mismatch: {seed}/{k}")
        details.update({f"{k}_{seed}": v for k, v in d.items() if k not in base_keys})
    for name, index in subtypes.items():
        for src, dst in combinations(cross.SEEDS, 2):
            pair(folds[src], folds[dst], base["subtype"] == index,
                 dict(subtype=name, seed=src, target=dst), tables, files)
    return details


def publish(folder, family, tables):
    lines = [f"# E8-A · {family} 跨划分诊断", "",
             "按源文件和原始行号配对，方向为左折到右折。main 为 M2 原 K2。误认指接纳为已知攻击。",
             "", "## 各折去向及训练重合敏感性"]

    def show(name, header, keys, select=lambda r: True):
        report.md(lines, header.split(), [[report.fmt(r[k]) if isinstance(r[k], float) else
                  ("—" if r[k] is None else r[k]) for k in keys.split()]
                  for r in tables[name] if select(r)])

    show("operating", "子型 划分 样本 分母 预测正常 拒识 放行 误认",
         "subtype seed subset n pred_normal reject_n pass_n attack_n", lambda r: r["setting"] == "K2")
    lines += ["", "neither 排除本折训练库中变换后 68 维完全重合或最大坐标差不超过 0.0001 的记录。",
              "", "## 主工作点放行变化", "",
              "新增含拒识或误认转放行，找回为反向。净差等于预测改变组净差加两折均预测正常组净差。清理后同时排除两折任一训练库的重合与近重复。"]
    show("decomposition", "子型 从 到 改预测数 均预测正常 新增 找回 净差 改预测净差 均正常净差 清理后分母 清理后净差",
         "subtype seed target pred_changed both_normal added recovered net changed_net both_normal_net clean_n clean_net",
         lambda r: r["setting"] == "main")
    lines += ["", "## 主工作点三种去向转移", "",
              "行是原去向，末三列为目标折去向。reject、pass、attack 分别表示拒识、放行、误认。"]
    show("matrix", "子型 从 到 原去向 拒识 放行 误认", "subtype seed target origin reject pass attack",
         lambda r: r["setting"] == "main" and r["subset"] == "all")
    lines += ["", "## 两折均预测正常者的验证分位", "",
              "分别用本折真实正常验证距离计算百分位。变化为逐条分位差的中位数，单位为百分点。"]
    show("shifts", "子型 从 到 组别 条数 原分位% 新分位% 变化 下降 上升",
         "subtype seed target subset n from_pct to_pct median_shift_pp lower higher",
         lambda r: r["setting"] == "main")
    lines += ["", "## 来源集中度", "", "按文件每万行分段。前五段按本方向翻转数选取，背景为同段在整个子型中的条数。"]
    show("concentration", "子型 从 到 方向 翻转数 前五段 背景 子型总数 原始特征组数 前十组",
         "subtype seed target direction n top5 background total unique_groups top10_groups")
    lines += ["", "## 按原预测类别统计接纳数", "", "Normal 行为放行，其余行为误认。"]
    show("predictions", "子型 划分 原预测 分母 M0 M2", "subtype seed prediction n M0_accepted M2_accepted")
    lines += ["", "## 原全库阈值下的距离增大与越界", "", "仅统计预测正常的未知流量，增大指平方距离差超过 1e−12。"]
    show("crossings", "划分 设置 对照 增大 增大且越界 增大仍放行 增大仍拒识",
         "seed setting contrast larger base_larger_cross base_larger_still_pass base_larger_still_reject",
         lambda r: r["population"] == "unknown")
    lines += ["", "## 每档验证 FAR 上限下的放行数", "", "同折共享样本，各档不可累加。"]
    show("operating", "子型 划分 设置 q 半径 放行", "subtype seed setting q radius pass_n",
         lambda r: r["subset"] == "all" and r["setting"] != "K2")
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(slug, e8, data, output, workers=4):
    family = FAMILIES[slug]
    require(workers > 0, "Expected positive worker count")
    for src in [e8, *data]:
        require(not output.resolve().is_relative_to(src.resolve()), "Use separate output")
    tables = {k: [] for k in ("crossings", "cdf", "bands", "predictions", "operating",
                              "matrix", "decomposition", "shifts", "concentration", "sources")}
    inputs, folds = [], {}
    meta = None
    for seed in cross.SEEDS:
        root = e8/slug/f"seed_{seed}"
        path = cross.locate(root, seed, [d/slug for d in data])
        print(f"{family}/{seed}: {path}", flush=True)
        inputs.append(dict(seed=seed, root=str(root.resolve()), evaluation=ar.digest(root/"evaluation"),
                           data=str(path.resolve()), fingerprint=ar.digest(path)))
        current, folds[seed] = load(root, path, seed, family, tables, workers)
        require(meta is None or meta == current, "Cross-split file or subtype mapping mismatch")
        meta = current
    details = compare(folds, meta, tables)
    key = dict(inputs=inputs, family=family, files=meta[0], subtypes=meta[1], epsilon=EPS,
               numpy=np.__version__, scipy=scipy.__version__, code={Path(f).name: sha256(Path(f))
               for f in (__file__, cross.__file__, holdout.__file__, ar.__file__, run.__file__, report.__file__)})

    def save(folder):
        for name, rows in tables.items():
            table(folder/(name+".csv"), rows)
        np.savez_compressed(folder/"matched.npz", **details)
        write(folder/"inputs.json", key)
        publish(folder, family, tables)

    stage(output/(slug+"_cross"), key, save)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=FAMILIES)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--e8-root", type=Path, default=run.ROOT/"e8_68d")
    p.add_argument("--data-root", type=Path, action="append")
    p.add_argument("--output", type=Path, default=run.ROOT/"e8_a_68d")
    args = p.parse_args()
    os.umask(0o077)
    data = args.data_root or [cross.DATA/n for n in ("e0_85_68d", "e0_85_68d_e8")]
    for slug in [args.family] if args.family else FAMILIES:
        execute(slug, args.e8_root, data, args.output, args.workers)


if __name__ == "__main__":
    main()
