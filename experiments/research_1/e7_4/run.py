"""CPU-only post-hoc comparison at shared validation FAR budgets, DoS/42."""
import argparse
import os
from pathlib import Path

import numpy as np

from common.checksums import sha256
from ..e1 import metrics, storage
from ..e1.metrics import CLASSES, N
from ..e1.storage import read, stage, table, write
from ..e7 import run as e7

SOURCE = e7.OUTPUT
OUTPUT = e7.e1.ROOT/"outputs/research_1/e7_4_68d/dos/seed_42"
METHODS = ("G1", "G2", "G3", "M2")
PAIRS = e7.PAIRS + (("M2", "G1"),)
BUDGETS = (.01, .015, .02, .025, .03)
QS = np.arange(9500, 10001)/10000
MIN_KRR, EPS = .95, 1e-9


def checked(folder, name):
    path = folder/name
    e7.require(sha256(path) == read(folder/"complete.json")["files"][name], f"Modified E7 input: {path}")
    return path


def load(folder, split, original):
    validation = split == "validation"
    name = "validation.npz" if validation else split+"_decisions.npz"
    keys = ["y", "pred", "file_id", "source_row", "all", "local"]
    if validation:
        keys.append("local_true")
    else:
        keys.extend(m+"_out" for m in METHODS if original["policies"][m]["q"] is not None)
    with np.load(checked(folder, name), allow_pickle=False) as saved:
        data = {k: saved[k] for k in keys}
    y, pred = data["y"], data["pred"]
    e7.require(len(y) and all(v.shape == (len(y),) for v in data.values()), f"Bad shape: {split}")
    e7.require(pred.dtype.kind in "iu" and np.all((pred >= 0) & (pred < N)), "Invalid predictions")
    e7.require(np.all(y == -1) if split == "unknown_test" else
               np.array_equal(np.unique(y), np.arange(N)), f"Invalid labels: {split}")
    for k in ("all", "local", "local_true"):
        if k in data:
            e7.require(np.all(np.isfinite(data[k]) & (data[k] >= 0)), f"Bad distances: {split}/{k}")
    return data


def validation_grid(data, method):
    """Search sorted deployment distances once per predicted class, including ties."""
    y, pred = data["y"], data["pred"]
    scope, by_class = e7.METHODS[method]
    estimate = data["local_true"] if scope == "local" else data["all"]
    deployed = data[scope]
    if by_class:
        radii = np.column_stack([np.quantile(estimate[y == i], QS, method="higher")
                                 for i in range(N)])
    else:
        radii = np.repeat(np.quantile(estimate, QS, method="higher")[:, None], N, axis=1)
    retained = sum(np.searchsorted(np.sort(deployed[pred == i]), radii[:, i], side="right")
                   for i in range(N))
    # Normal predicted as an attack is a false alarm with either final verdict.
    normal = y == 0
    passed = np.searchsorted(np.sort(deployed[normal & (pred == 0)]), radii[:, 0], side="right")
    n = int(normal.sum())
    return [dict(method=method, q=float(q), radii=radii[i].tolist(),
                 val_krr=float(retained[i]/len(y)), val_far=float((n-passed[i])/n),
                 val_retained=int(retained[i]), val_false_alarms=int(n-passed[i]))
            for i, q in enumerate(QS)]


def select(rows, budget):
    def deficits(row):
        return max(0., MIN_KRR-row["val_krr"]), max(0., row["val_far"]-budget)
    valid = [r for r in rows if max(deficits(r)) <= EPS]
    r = min(valid, key=lambda x: x["q"]) if valid else min(
        rows, key=lambda x: (sum(deficits(x)), x["q"]))
    a, b = deficits(r)
    return dict(r, budget=budget, status="fixed" if valid else "infeasible",
                q=r["q"] if valid else None, val_q=r["q"], krr_gap=a, far_gap=b,
                feasible_count=len(valid), val_far_minus_budget_pp=100*(r["val_far"]-budget))


def freeze(source):
    folder = source/"locked"
    old = read(checked(folder, "boundaries.json"))
    data = load(folder, "validation", old)
    grids = {}
    for m in METHODS:
        grid = validation_grid(data, m)
        index = {r["q"]: r for r in grid}
        # Reconstruct all E7 calibration anchors before refining the grid.
        prior = old["grids"][m]
        e7.require([r["q"] for r in prior] == list(metrics.QS), "Expected five E7 anchors")
        for row in prior:
            fresh = index[row["q"]]
            e7.require(fresh["radii"] == row["radii"] and fresh["val_krr"] == row["krr"]
                       and fresh["val_far"] == row["far"], f"E7 validation mismatch {m} q={row['q']}")
        grids[m] = grid
    choices = [select(grids[m], b) for b in BUDGETS for m in METHODS]
    print("Reproduced all 20 E7 validation anchors. Selected", sum(r["q"] is not None for r in choices),
          "of", len(choices), "working points.")
    return grids, choices


def flat(row):
    return {**{k: v for k, v in row.items() if k != "radii"},
            **{"radius_"+c: v for c, v in zip(CLASSES, row["radii"])}}


def publish_lock(path, source):
    grids, choices = freeze(source)
    table(path/"candidates.csv", [flat(r) for grid in grids.values() for r in grid])
    write(path/"choices.json", choices)


def test_data(source, split, old):
    data = load(source/"evaluation", split, old)
    for m in METHODS:
        q = old["policies"][m]["q"]
        if q is not None:
            row = next(r for r in old["grids"][m] if r["q"] == q)
            out, _ = e7.verdict(data, row)
            e7.require(np.array_equal(out, data[m+"_out"]), f"E7 replay failed: {split}/{m}")
    return data


def evaluate(path, source, choices):
    old = read(checked(source/"locked", "boundaries.json"))
    known, unknown = [test_data(source, s, old) for s in e7.SPLITS]
    print("Original E7 decisions verified. Evaluating locked budgets.")
    rows = []
    for choice in choices:
        result = flat(choice)
        if choice["q"] is not None:
            result.update(e7.measure(known, unknown, choice))
            result["test_far_minus_budget_pp"] = 100*(result["far"]-choice["budget"])
        rows.append(result)
    write(path/"results.json", rows)


def pairs(rows):
    for budget in BUDGETS:
        by_name = {r["method"]: r for r in rows if r["budget"] == budget}
        for left, right in PAIRS:
            a, b = by_name[left], by_name[right]
            ok = a["q"] is not None and b["q"] is not None
            row = dict(budget=budget, contrast=left+"-"+right, left_q=a["q"], right_q=b["q"],
                       status="fixed" if ok else "unavailable")
            if ok:
                for key in (*e7.DELTAS, "val_far", "val_krr", "correct_accept"):
                    row[key+"_pp"] = 100*(a[key]-b[key])
                for key in ("pass_n", "reject_n", "as_attack_n", "false_alarms", "retained"):
                    row[key+"_delta"] = a[key]-b[key]
                row.update(left_limit=a["limiting_class"], right_limit=b["limiting_class"])
            yield row


def summarize(path, rows):
    comparisons = list(pairs(rows))
    table(path/"metrics.csv", rows)
    table(path/"pairs.csv", comparisons)
    lines = ["# E7-4 · DoS / 42 · 相同验证误报预算下的近邻对照", "",
             "事后分析。验证 KRR ≥ 95%，每组在 0.9500 至 1.0000 间按 0.0001 步长"
             "取最小可行 q。验证上限相同，实际测试 FAR 仍可能不同。"
             "原 E7 五档验证结果及已选测试判决均已复核。",
             "", "G1 全库全局阈值，G2 类内全局阈值，G3 全库逐类阈值，M2 类内逐类阈值。",
             "", "## 全量测试", "",
             "|验证上限|组别|q|验证 FAR|验证 KRR|测试 FAR|测试 KRR|最低 CAR（类）|DoS 拒识|误认攻击数|DoS 放行|",
             "|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    missing = []
    for r in rows:
        cells = [f"{r['budget']:.1%}", r["method"]]
        if r["q"] is None:
            cells += ["无可行点"] + ["—"]*8
            missing.append(f"- {r['method']}，预算 {r['budget']:.1%}，最近验证 q={r['val_q']:.4f}，"
                           f"KRR 缺口 {100*r['krr_gap']:.4f}、FAR 超额 {100*r['far_gap']:.4f} 个百分点。")
        else:
            cells += [f"{r['q']:.4f}", *[f"{r[k]:.4%}" for k in ("val_far", "val_krr", "far", "krr")],
                      f"{r['min_car']:.3%}（{r['limiting_class']}）",
                      f"{r['reject_n']:,}（{r['urr']:.3%}）", str(r["as_attack_n"]),
                      f"{r['pass_n']:,}（{r['unknown_pass']:.3%}）"]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", *missing, "", "## 配对差值", "",
              "左减右。放行差为负表示少漏放，误报差为正表示多误报。除条数外均为百分点。"
              "每档前两行比较检索范围，接着两行比较阈值，末行比较完整方法与常规全库近邻。",
              "", "|预算|配对|验证 FAR 差|测试 FAR 差|误报条数差|放行差|放行条数差|拒识差|最低 CAR 差|KRR 差|",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in comparisons:
        cells = [f"{r['budget']:.1%}", r["contrast"]]
        for k in ("val_far_pp", "far_pp", "false_alarms_delta", "unknown_pass_pp",
                  "pass_n_delta", "urr_pp", "min_car_pp", "krr_pp"):
            cells.append("—" if k not in r else (f"{r[k]:+.4f}" if k.endswith("_pp") else f"{r[k]:+d}"))
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", "五档复用相同测试样本。结合实际 FAR、KRR 和逐类 CAR 解读，避免按测试表现重选预算。"
              "各类计数、正确接纳率与排序指标见 metrics.csv。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(source, out, check=False):
    marker = source/"locked/complete.json"
    key = read(marker)["key"]
    e7.require(key["m"] == 10 and key["classes"] == list(CLASSES)
               and key["code"] == sha256(Path(e7.__file__)), "Expected matching E7 code, classes and k=10")
    if check:
        freeze(source)
        print("Preflight OK. No test arrays opened or results written.")
        return
    e7.require(not out.resolve().is_relative_to(source.resolve()), "Use separate E7-4 output")
    lock, ev = out/"locked", out/"evaluation"
    if out.exists() and any(out.iterdir()) and not (lock/"complete.json").is_file():
        raise ValueError("Unrecognized output. Specify a new --output.")
    dependencies = [Path(mod.__file__) for mod in (metrics, storage, e7.fixed)]
    config = dict(source=str(source.resolve()), e7_lock=sha256(marker), code=sha256(Path(__file__)),
                  numpy=np.__version__, budgets=list(BUDGETS), min_krr=MIN_KRR,
                  q_range=[.95, 1., .0001], dependencies={p.name: sha256(p) for p in dependencies})
    stage(lock, config, lambda p: publish_lock(p, source))
    choices = read(lock/"choices.json")
    upstream = source/"evaluation/complete.json"
    e7.require(read(upstream)["key"] == config["e7_lock"], "E7 evaluation belongs to another lock")
    stage(ev, dict(lock=sha256(lock/"complete.json"), e7_eval=sha256(upstream)),
          lambda p: evaluate(p, source, choices))
    stage(out/"summary", sha256(ev/"complete.json"),
          lambda p: summarize(p, read(ev/"results.json")))
    print("E7-4 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e7", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    execute(args.e7, args.output, args.check)
