"""Read-only analysis of E0, E3-1, E5 and E6 artifacts."""
import argparse
import csv
import math
import re
from zipfile import BadZipFile
from datetime import datetime
from pathlib import Path

import numpy as np

from common.checksums import sha256
from ..e1.metrics import CLASSES, ratio
from ..e1.storage import read, table, write

ROOT = Path(__file__).resolve().parents[3]
SIZES = {"Hulk": 231073, "GoldenEye": 10293, "slowloris": 5796, "Slowhttptest": 5499}
FAMILIES = {"Infiltration": 36, "Heartbleed": 11, "combined": 47}
METHODS = ("M0", "M2")
DEST = ("reject", "pass", "attack")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def marker(folder):
    return folder / "complete.json"


def verified(path):
    meta = read(marker(path.parent))
    hashes = meta.get("files", meta.get("sha256"))
    require(sha256(path) == hashes[path.name], f"校验和不符 {path}")
    return path


def fold(data, seed):
    m = read(verified(data / "split_manifest.json"))
    require((m["holdout"], m["seed"], m["feature_count"]) == ("DoS", seed, 68)
            and read(marker(data))["key"] == f"{m['source_key']}:DoS:{seed}"
            and m["splits"]["unknown_test"]["families"] == {"DoS": sum(SIZES.values())},
            f"E0 划分不符 {data}")
    return sha256(marker(data))


def chain(folder, identity):
    lock = marker(folder / "locked")
    key = read(lock)["key"]
    require(key["e0"] == identity and key["c4"] and
            read(marker(folder / "evaluation"))["key"] == sha256(lock),
            f"模型或划分来源不符 {folder}")
    return key["c4"]


def load_rows(path, fields):
    # Sort independently. Never assume that two NPZ archives use the same order.
    with np.load(verified(path), allow_pickle=False) as data:
        cols = {k: data[k] for k in ("file_id", "source_row", "y", *fields)}
    f, r = cols["file_id"], cols["source_row"]
    require(f.ndim == 1 and len(f) and all(a.shape == f.shape and a.dtype.kind in "iu"
            for a in cols.values()), f"数组形状或类型异常 {path}")
    idx = np.lexsort((r, f))
    rows = {k: a[idx] for k, a in cols.items()}
    f, r = rows["file_id"], rows["source_row"]
    require(not np.any((f[1:] == f[:-1]) & (r[1:] == r[:-1])), f"重复来源编号 {path}")
    if "pred" in rows:
        pred = rows["pred"]
        require(np.all((pred >= 0) & (pred < len(CLASSES))), f"预测类异常 {path}")
        for k in fields:
            if k.endswith("_out"):
                require(np.all((rows[k] == -1) | (rows[k] == pred)), f"非固定预测类 {path} {k}")
    return rows


def match(left, right):
    for key in left.keys() & right.keys():
        require(np.array_equal(left[key], right[key]), f"逐条匹配失败 {key}")


def counts(out):
    n = len(out)
    values = [int(np.sum(mask)) for mask in (out == -1, out == 0, out > 0)]
    require(sum(values) == n, "去向计数不守恒")
    return dict(n=n, **dict(zip(DEST, values)),
                **{k+"_rate": ratio(v, n) for k, v in zip(DEST, values)})


def paired(label, e3, e5):
    match(e3, e5)
    old, wide = e3["B1_q97_out"], e3["B1_q98_out"]
    m0, m2 = e5["M0_out"], e5["M2_out"]
    require(np.array_equal(old, m0), f"{label} B1_q97 与 M0 不一致")
    require(np.all((old == -1) | (old == wide)), "放宽半径后出现反向变化")
    y = e5["y"]
    dos = label == "DoS"
    keep = y == (-1 if dos else 0)
    require(keep.any() and (keep.all() if dos else np.all(y >= 0)), "真实标签异常")
    old, wide, m2 = (x[keep] for x in (old, wide, m2))
    groups = [("pass", wide == 0), ("attack", wide > 0)]
    added = []
    for name, mask in groups:
        row = counts(m2[(old == -1) & mask])
        added.append(dict(population=label, new_destination=name, **row,
                          false_alarms=None if dos else row["reject"] + row["attack"]))
    matrix = [dict(population=label, M0=name, **counts(m2[mask]))
              for name, mask in zip(DEST, (old == -1, old == 0, old > 0))]
    net = int(np.sum(old == 0)) - int(np.sum(m2 == 0))
    require(matrix[1]["reject"] - matrix[0]["pass"] == net, "净放行变化核对失败")
    return added, matrix, net


def subtype_stats(e0, e5, names):
    match(e0, e5)
    ids = e0["subtype_id"]
    require(len(ids) == sum(SIZES.values()) and np.all(e0["y"] == -1), "DoS 分母异常")
    masks = {}
    for name, n in SIZES.items():
        mask = ids == names.index("DoS " + name)
        require(mask.sum() == n, f"{name} 样本数异常")
        masks[name] = mask
    result = []
    for method in METHODS:
        out = e5[method+"_out"]
        rows = [dict(method=method, scope=k, **counts(out[v])) for k, v in masks.items()]
        result.extend(rows)
        result.append(dict(method=method, scope="micro", **counts(out)))
        result.append(dict(method=method, scope="without_Hulk", **counts(out[~masks["Hulk"]])))
        result.append(dict(method=method, scope="macro",
                           **{k: sum(r[k] for r in rows)/len(rows)
                              for k in (d+"_rate" for d in DEST)}))
    return result


def summary(folder, name):
    path = folder / "summary" / name
    require(read(marker(path.parent))["key"] == sha256(marker(folder / "evaluation")),
            f"汇总来源不符 {path}")
    with verified(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metrics(rows, method, test):
    row, = [r for r in rows if r["method"] == method and
            (not test or (r["subset"] == "all" and r["arm"] == "C4"))]
    require(row["status"] == "fixed", f"{method} 工作点不可用")
    keys = ["q", "far", "krr", "correct_accept"]
    if test:
        keys += ["min_car", "urr", "unknown_pass", "unknown_as_attack"]
    vals = {k: float(row[k]) for k in keys}
    require(all(0 <= v <= 1 for v in vals.values()), "比例越界")
    if not test:
        return {"val_"+k: v for k, v in vals.items()}
    n = int(row["unknown_n"])
    require(n == sum(SIZES.values()), "E5 非全量 DoS")
    result = dict(q=vals["q"], test_far=vals["far"], test_krr=vals["krr"],
                  test_correct_accept=vals["correct_accept"], min_car=vals["min_car"],
                  limiting_class=row["limiting_class"], known_n=int(row["known_n"]), dos_n=n)
    for dest, key in zip(DEST, ("urr", "unknown_pass", "unknown_as_attack")):
        raw = vals[key]*n
        require(math.isclose(raw, round(raw), abs_tol=1e-7), "无法恢复整数计数")
        result["dos_"+dest] = round(raw)
        result["dos_"+dest+"_rate"] = vals[key]
    require(sum(result["dos_"+d] for d in DEST) == n, "DoS 计数不守恒")
    return result


def extra(rows, method):
    result = {}
    for family, total in FAMILIES.items():
        values = {}
        for row in rows:
            if (row["method"], row["family"]) == (method, family):
                v = row["verdict"]
                require(v in (*CLASSES, "Unknown") and v not in values and int(row["count"]) > 0,
                        "E6 判决异常")
                values[v] = int(row["count"])
        require(sum(values.values()) == total, f"{method} {family} 分母异常")
        reject, passed = values.get("Unknown", 0), values.get("Normal", 0)
        for d, n in zip(DEST, (reject, passed, total-reject-passed)):
            result[family+"_"+d] = n
    for d in DEST:
        require(result["combined_"+d] == result["Infiltration_"+d]+result["Heartbleed_"+d],
                "E6 合并计数不符")
    return result


def analyze_a(e3, e5, out, lines):
    identity = read(marker(e3/"locked"))["key"]["e0"]
    require(chain(e3, identity) == chain(e5, identity), "C4 不一致")
    added, matrix, nets = [], [], {}
    for pop, split in (("DoS", "unknown_test"), ("Normal", "known_test")):
        name = split+"_decisions.npz"
        left = load_rows(e3/"evaluation"/name, ("pred", "B1_q97_out", "B1_q98_out"))
        right = load_rows(e5/"evaluation"/name, ("pred", "M0_out", "M2_out"))
        if pop == "DoS":
            require(len(left["y"]) == sum(SIZES.values()), "DoS 分母异常")
        a, b, nets[pop] = paired(pop, left, right)
        added.extend(a)
        matrix.extend(b)
    table(out/"A_added.csv", added)
    table(out/"A_transitions.csv", matrix)
    lines.extend(["", "## A · DoS/42 单中心从 0.97 放宽至 0.98", "",
                  "|真实类别|新增去向|条数|M2 拒识|拒识率|M2 正常放行|放行率|M2 误认攻击|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in added:
        dest = "正常放行" if r["new_destination"] == "pass" else "误认攻击"
        lines.append(f"|{r['population']}|{dest}|{r['n']}|{r['reject']}|{pct(r['reject_rate'])}|"
                     f"{r['pass']}|{pct(r['pass_rate'])}|{r['attack']}|")
    lines += ["", "### 全量判决转移", "",
              "|真实类别|M0 去向|分母|M2 拒识|M2 正常放行|M2 误认攻击|",
              "|---|---|---:|---:|---:|---:|"]
    for r in matrix:
        lines.append(f"|{r['population']}|{r['M0']}|{r['n']}|{r['reject']}|{r['pass']}|{r['attack']}|")
    lines += ["", f"全部 DoS 中，M0 放行、M2 拒识 {matrix[1]['reject']} 条，"
              f"反向 {matrix[0]['pass']} 条。净减少放行 {nets['DoS']} 条，已核对。",
              "新增放行组原本被 M0 拒识，不能计入 M0 放行转 M2 拒识的条数。"]
    if added[0]["n"] and added[2]["n"]:
        gap = added[0]["reject_rate"] - added[2]["reject_rate"]
        lines.append(f"新增放行组中，DoS 拒识率减去正常误拒率为 {gap*100:+.2f} 个百分点。")


def pct(value):
    return "不适用" if value is None else f"{value:.2%}"


def analyze_subtypes(data, e5, out, lines, original):
    e0 = load_rows(data/"unknown_test.npz", ("subtype_id",))
    names = read(verified(data/"label_mapping.json"))["subtypes"]
    decisions = load_rows(e5/"evaluation/unknown_test_decisions.npz", ("pred", "M0_out", "M2_out"))
    if original and Path(original["e5"]) != e5:
        prior = load_rows(Path(original["e5"])/"evaluation/unknown_test_decisions.npz",
                          ("pred", "M0_out", "M2_out"))
        match(prior, decisions)
        lines.append("\nA 与 B 采用不同版本的 E5，已按来源核对全部 DoS 的预测及 M0、M2 判决一致。")
    rows = subtype_stats(e0, decisions, names)
    table(out/"B_subtypes.csv", rows)
    lines.extend(["", "## B · DoS/42 子型", "",
                  "|子型|分母|M0 拒识|M2 拒识|拒识差（百分点）|M0 放行|M2 放行|放行差（百分点）|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for a, b in zip(rows[:len(rows)//2], rows[len(rows)//2:]):
        lines.append(f"|{a['scope']}|{a.get('n','—')}|{pct(a['reject_rate'])}|{pct(b['reject_rate'])}|"
                     f"{100*(b['reject_rate']-a['reject_rate']):+.2f}|{pct(a['pass_rate'])}|"
                     f"{pct(b['pass_rate'])}|{100*(b['pass_rate']-a['pass_rate']):+.2f}|")
    lines.append("\nmicro 按流量汇总，without_Hulk 排除 Hulk 后按流量汇总，macro 为四子型等权平均。")

    return {r["method"]: r for r in rows if r["scope"] == "micro"}

def discover(root, pattern):
    return sorted({p.parent for p in root.rglob(pattern)}, key=lambda p: ("rerun" in str(p), str(p)))


def linked(e5, e6):
    k = read(marker(e6/"evaluation"))["key"]
    lock = marker(e5/"locked")
    ref = read(lock)["key"]
    return (k["e5"] == sha256(lock) and k["e5eval"] == sha256(marker(e5/"evaluation"))
            and all(k[v] == ref[v] for v in ("e0", "c4")))


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    issues, sources, rows = [], {}, []
    lines = ["# 补充分析 A、B", "", "所有差值按 M2 减 M0 计算，净减少放行按 M0 减 M2 计算。"]

    def attempt(label, action):
        try:
            return action()
        except (BadZipFile, EOFError, OSError, KeyError, ValueError, TypeError, IndexError, StopIteration) as exc:
            issues.append(f"{label} · {type(exc).__name__} {exc or '没有匹配的产物'}")
            return None

    data, outputs = root/"data/research_1", root/"outputs/research_1"
    folds = discover(data, "split_manifest.json")
    locks = [p.parent for p in discover(outputs, "locked/complete.json")]
    def group(prefix):
        return [p for p in locks if any(s.startswith(prefix) for s in p.relative_to(outputs).parts)]
    def usable(paths, stage):
        result = []
        for path in paths:
            meta = attempt(str(path), lambda: read(marker(path/stage))["key"])
            if isinstance(meta, dict) and meta.get("e0") and meta.get("c4"):
                result.append(path)
        return result

    e5s = usable(group("e5_68d"), "locked")
    e6s = [p.parent for p in discover(outputs, "evaluation/complete.json")
           if any(s.startswith("e6_extra_68d") for s in p.relative_to(outputs).parts)]
    e6s = usable(e6s, "evaluation")

    def choose_a():
        for e3 in usable(group("e3_1_q95_99_68d"), "locked"):
            k = read(marker(e3/"locked"))["key"]
            for e5 in e5s:
                ref = read(marker(e5/"locked"))["key"]
                if (all(k[v] == ref[v] for v in ("e0", "c4"))
                        and all(re.search(r"/seed_42(?![0-9])", str(p)) for p in (e3, e5))):
                    sources["A"] = dict(e3=str(e3), e5=str(e5), e0=k["e0"], c4=k["c4"])
                    return analyze_a(e3, e5, out, lines)
        raise ValueError("找不到同一 E0 和 C4 的 E3-1、E5 seed_42")
    attempt("A", choose_a)

    for seed in (42, 17, 2026):
        choices = []
        for p in folds:
            m = attempt(str(p), lambda: read(p/"split_manifest.json"))
            if not m or (m.get("seed"), m.get("holdout"), m.get("feature_count")) != (seed, "DoS", 68):
                continue
            identity = attempt(str(p), lambda: fold(p, seed))
            if not identity:
                continue
            for e5 in e5s:
                if read(marker(e5/"locked"))["key"]["e0"] != identity:
                    continue
                if not attempt(str(e5), lambda: chain(e5, identity)):
                    continue
                e6 = next((x for x in e6s if attempt(str(x), lambda: linked(e5, x))), None)
                choices.append((p, e5, e6))
        pair = [dict(seed=seed, method=m) for m in METHODS]
        rows.extend(pair)
        if not choices:
            issues.append(f"seed {seed} 缺少可核验的 E0、E5 组合")
            continue
        p, e5, e6 = max(choices, key=lambda x: x[2] is not None)
        sources[str(seed)] = dict(e0=str(p), e5=str(e5), e6=str(e6) if e6 else None)
        micro = None
        if seed == 42:
            micro = attempt("B 子型", lambda: analyze_subtypes(p, e5, out, lines, sources.get("A")))
        for name in ("metrics.csv", "validation.csv", "destinations.csv"):
            folder = e6 if name == "destinations.csv" else e5
            if not folder:
                issues.append(f"seed {seed} 缺少与 E5 对应的 E6")
                continue
            records = attempt(f"{seed} {name}", lambda: summary(folder, name))
            if records is None:
                continue
            for r in pair:
                def extract():
                    if name == "destinations.csv":
                        return extra(records, r["method"])
                    vals = metrics(records, r["method"], name == "metrics.csv")
                    if micro and name == "metrics.csv":
                        require(all(vals["dos_"+d] == micro[r["method"]][d] for d in DEST),
                                "逐样本汇总与 E5 全量结果不一致")
                    if "q" in r:
                        require(r["q"] == vals["val_q"], "验证与测试 q 不符")
                    return vals
                r.update(attempt(f"{seed} {name} {r['method']}", extract) or {})
    table(out/"B_seeds.csv", rows)
    write(out/"sources.json", sources)
    lines += ["", "## B · 三次已知集划分", "",
              "|种子|方法|q|验证 FAR|测试 FAR|验证 KRR|测试 KRR|测试最低 CAR|DoS 拒识|DoS 放行|补充拒识/47|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        cells = [pct(r[k]) if k in r else "缺" for k in (
            "val_far", "test_far", "val_krr", "test_krr", "min_car", "dos_reject_rate", "dos_pass_rate")]
        lines.append(f"|{r['seed']}|{r['method']}|{r.get('q','缺')}|"+ "|".join(cells)
                     + f"|{r.get('combined_reject','缺')}|")
    lines += ["", "三次划分复用未知样本，分开报告。完整三种去向及限制类别见 CSV。", "",
              "## 缺项与核验异常", "", *["- "+x for x in issues or ["无"]]]
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines), "\n", out)
    return 2 if issues else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="新建的输出目录")
    args = parser.parse_args()
    dest = args.output or args.root/"outputs/research_1/supplement_ab"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    raise SystemExit(run(args.root, dest))
