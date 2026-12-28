"""E7 on DoS/42. Lock all 5 x 5 validation candidates before opening tests."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import fixed95 as fixed
from ..e1 import run as e1
from ..e1.metrics import CLASSES, N, QS, classification, unknown_rates
from ..e1.storage import Fold, read, stage, table, write
from ..e5 import run as e5
from ..e6.run import verified

OUTPUT = e1.ROOT/"outputs/research_1/e7_68d/dos/seed_42"
# name -> (online score, class-specific thresholds)
METHODS = {"MSP": ("msp", False), "G1": ("all", False), "G2": ("local", False),
           "G3": ("all", True), "M2": ("local", True)}
PAIRS = (("G2", "G1"), ("M2", "G3"), ("G3", "G1"), ("M2", "G2"))
DELTAS = ("unknown_pass", "urr", "far", "min_car", "krr", "unknown_as_attack")
SPLITS = ("known_test", "unknown_test")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def discover(root, data=None, c4=None, source=None):
    """Match actual E0 and C4 complete.json hashes, including *_rerun outputs."""
    outputs = root/"outputs/research_1"
    folds = [data] if data else [p.parent for p in (root/"data/research_1").rglob("split_manifest.json")]
    models = [c4] if c4 else [p.parent for p in outputs.rglob("fit/C4/complete.json")]
    runs = [source] if source else [p.parent.parent for p in outputs.rglob("locked/complete.json")
                                    if any(s.startswith("e5_68d") for s in p.parts)]

    def index(paths):
        return {sha256(p/"complete.json"): p for p in paths if (p/"complete.json").is_file()}

    by_data = index([p for p in folds if (p/"complete.json").is_file()
                     and str(read(p/"complete.json").get("key")).endswith(":DoS:42")])
    by_model = index(models)
    for p in sorted(runs, key=lambda x: ("rerun" in str(x), str(x))):
        key = read(p/"locked/complete.json")["key"]
        if (key["e0"] in by_data and key["c4"] in by_model
                and (p/"summary/candidates.csv").is_file()
                and all((p/"evaluation"/(s+"_decisions.npz")).is_file() for s in SPLITS)):
            return by_data[key["e0"]], by_model[key["c4"]], p
    raise ValueError("No matching DoS/42 E0, C4 and E5. Specify --data, --c4, --e5.")


def e5_reference(source, fold, c4):
    lock, ev, summary = [source/s/"complete.json" for s in ("locked", "evaluation", "summary")]
    key = read(lock)["key"]
    require(key["e0"] == fold.identity and key["c4"] == sha256(c4/"complete.json")
            and key["m"] == e5.M and read(ev)["key"] == sha256(lock)
            and read(summary)["key"] == sha256(ev), "E5 provenance mismatch")
    m2 = read(verified(lock.parent/"boundaries.json", lock))["M2"]
    require(m2["status"] == "fixed", "E5 has no locked M2 working point")
    with verified(summary.parent/"candidates.csv", summary).open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "M2"]
    require([float(r["q"]) for r in rows] == list(QS), "Expected all five E5 M2 candidates")
    return m2, rows


@torch.inference_mode()
def forward(fold, split, model, device):
    data = fold.load(split)
    model.eval()
    pred, z, msp = [], [], []
    for x in torch.as_tensor(data.pop("X"), device=device).split(8192):
        logits, features = model(x)
        require(torch.isfinite(logits).all() and torch.isfinite(features).all(), "Nonfinite C4")
        pred.append(logits.argmax(1).cpu().numpy().astype(np.int8))
        z.append(torch.nn.functional.normalize(features, dim=1).cpu().numpy())
        # Compute probabilities before rounding to avoid losing high-confidence tails.
        msp.append((1 - logits.double().softmax(1).amax(1)).cpu().numpy())
    return dict(data, z=np.concatenate(z), pred=np.concatenate(pred), msp=np.concatenate(msp))


def verdict(data, candidate):
    dist = data[METHODS[candidate["method"]][0]]
    radius = np.asarray(candidate["radii"])[data["pred"]]
    return np.where(dist <= radius, data["pred"], -1), dist-radius


def gaps(krr, far, rule):
    return max(0., e5.KRR_MIN-krr), max(0., far-e5.FAR_MAX) if rule == "K2" else 0.


def select(rows, rule):
    options = []
    for row in rows:
        a, b = gaps(row["krr"], row["far"], rule)
        options.append(dict(q=row["q"], krr_gap=a, far_gap=b, feasible=max(a, b) <= e5.EPS))
    valid = [r["q"] for r in options if r["feasible"]]
    closest = min(options, key=lambda r: (r["krr_gap"]+r["far_gap"], r["q"]))
    return dict(rule=rule, feasible_q=valid, q=min(valid) if valid else None, closest=closest)


def grid(val, method):
    scope, per_class = METHODS[method]
    estimate = val["local_true"] if scope == "local" else val[scope]
    groups = [estimate[val["y"] == i] for i in range(N)] if per_class else [estimate]
    require(np.isfinite(val[scope]).all() and all(len(g) and np.isfinite(g).all() for g in groups),
            "Invalid calibration distances")
    rows = []
    for q in QS:
        radii = [float(np.quantile(g, q, method="higher")) for g in groups]
        row = dict(method=method, q=q, radii=radii if per_class else radii*N)
        out, _ = verdict(val, row)
        rates = fixed.acceptance(val["y"], out)
        row.update(**rates, feasible=e5.feasible(rates))
        rows.append(row)
    return rows


def calibrate(path, fold, model, best, device, reference):
    saved, prior = reference
    val = forward(fold, "validation", model, device)
    require(classification(val["y"], val["pred"])["macro_f1"] == best["macro_f1"],
            "C4 validation Macro-F1 differs")
    train = e5.embed(fold, "train", model, device)
    groups, _, errors = e5.train_groups(train)
    domain, error = e5.fit_m2(groups, device)
    require(not errors and not error, f"Cannot build M2: {errors} {error}")
    for key, field in (("y", "local_true"), ("pred", "local")):
        print("Validation, class bank by", key, flush=True)
        val[field] = domain["score"](val, key)[1]
    local = grid(val, "M2")
    choices = {}
    for rule in ("K1", "K2"):
        published = select([dict(q=float(r["q"]), krr=float(r["krr"]), far=float(r["far"]))
                            for r in prior], rule)
        require(select(local, rule) == published, f"E5 {rule} candidates differ")
        choices[rule] = published
    for row, old in zip(local, prior):
        require(all(row[k] == float(old[k]) for k in ("krr", "far", "correct_accept", "min_car"))
                and str(row["feasible"]) == old["feasible"], f"E5 validation mismatch q={row['q']}")
    q = choices["K2"]["q"]
    require(q == saved["q"] and q is not None, "E5 M2 q differs")
    selected = next(r for r in local if r["q"] == q)
    require(np.allclose(selected["radii"], saved["radii"], atol=1e-12, rtol=0), "E5 radii differ")
    print("E5 validation reproduced. Computing full-bank validation distances.", flush=True)
    val["all"] = e5.kth(train["z"], val["z"], device)
    grids = {m: local if m == "M2" else grid(val, m) for m in METHODS}
    policies = {m: select(rows, "K2") for m, rows in grids.items()}
    policies["M2_K1"] = choices["K1"]
    write(path/"boundaries.json", dict(grids=grids, policies=policies, e5_replay=choices))
    np.savez(path/"validation.npz", **{k: v for k, v in val.items() if k != "z"})
    for m, policy in policies.items():
        print(m, "feasible", policy["feasible_q"], "selected", policy["q"])


def replay(fold, split, model, device, source, selected):
    data = forward(fold, split, model, device)
    ev = source/"evaluation"
    path = verified(ev/(split+"_decisions.npz"), ev/"complete.json")
    with np.load(path, allow_pickle=False) as old:
        for k in ("file_id", "source_row", "y", "pred", "z", "overlap_train_after"):
            require(np.array_equal(data[k], old[k]), f"E5 {split} mismatch: {k}")
        dist = old["M2_distance"]
        require(dist.shape == data["pred"].shape and np.all(np.isfinite(dist) & (dist >= 0)),
                "Bad E5 distance")
        data["local"] = dist
        out, score = verdict(data, selected)
        require(np.array_equal(out, old["M2_out"]) and
                np.allclose(score, old["M2_score"], rtol=0, atol=1e-12),
                f"E5 M2 replay failed: {split}")
    print("Reproduced E5 M2 for every row:", split, flush=True)
    return data


def measure(known, unknown, row=None):
    if row is None:
        ko, uo = known["pred"], unknown["pred"]
        rank = {}
    else:
        ko, ks = verdict(known, row)
        uo, us = verdict(unknown, row)
        rank = fixed.ranking(ks, us, known["pred"] == known["y"])
    normal = known["y"] == 0
    rates = dict(**fixed.acceptance(known["y"], ko), **unknown_rates(uo), **rank,
                 false_alarms=int((ko[normal] != 0).sum()), retained=int((ko >= 0).sum()),
                 correct_n=int((ko == known["y"]).sum()), reject_n=int((uo == -1).sum()),
                 pass_n=int((uo == 0).sum()), as_attack_n=int((uo > 0).sum()))
    for i, c in enumerate(CLASSES):
        rates["correct_n_"+c] = int(((known["y"] == i) & (ko == i)).sum())
    return rates


def evaluate(path, fold, model, device, source, locked):
    q = locked["policies"]["M2"]["q"]
    selected = next(r for r in locked["grids"]["M2"] if r["q"] == q)
    known, unknown = [replay(fold, s, model, device, source, selected) for s in SPLITS]
    train = e5.embed(fold, "train", model, device)["z"]
    for split, data in zip(SPLITS, (known, unknown)):
        print("Full bank:", split, flush=True)
        data["all"] = e5.kth(train, data.pop("z"), device)
        require(np.all(np.isfinite(data["all"])), "Nonfinite full-bank distances")
        for name, policy in locked["policies"].items():
            if policy["q"] is not None:
                method = "M2" if name == "M2_K1" else name
                choice = next(r for r in locked["grids"][method] if r["q"] == policy["q"])
                data[name+"_out"] = verdict(data, choice)[0]
        np.savez(path/(split+"_decisions.npz"), **data)
    sweep = []
    for m, rows in locked["grids"].items():
        for r in rows:
            sweep.append(dict(method=m, q=r["q"], feasible=r["feasible"], val_far=r["far"],
                              val_krr=r["krr"], **measure(known, unknown, r)))
    write(path/"results.json", dict(start=measure(known, unknown), sweep=sweep))


def working_point(locked, sweep, name):
    policy = locked["policies"][name]
    m = "M2" if name == "M2_K1" else name
    ok = policy["q"] is not None
    q = policy["q"] if ok else policy["closest"]["q"]
    row = next(r for r in locked["grids"][m] if r["q"] == q)
    a, b = gaps(row["krr"], row["far"], policy["rule"])
    result = dict(method=m, rule=policy["rule"], status="fixed" if ok else "infeasible",
                  q=policy["q"], feasible_q=" ".join(map(str, policy["feasible_q"])),
                  val_q=q, val_far=row["far"], val_krr=row["krr"], krr_gap=a, far_gap=b)
    if ok:
        test = next(r for r in sweep if r["method"] == m and r["q"] == q)
        result.update({k: v for k, v in test.items() if k != "feasible"})
    return result


def differences(rows, scope):
    index = {r["method"]: r for r in rows}
    for left, right in PAIRS:
        a, b = index[left], index[right]
        result = dict(scope=scope, contrast=left+"-"+right, left_q=a["q"], right_q=b["q"],
                      left_feasible=a.get("feasible", a["q"] is not None),
                      right_feasible=b.get("feasible", b["q"] is not None))
        if a["q"] is not None and b["q"] is not None:
            result.update({k+"_pp": 100*(a[k]-b[k]) for k in DELTAS})
            result["pass_n_delta"] = a["pass_n"]-b["pass_n"]
        yield result


def summarize(path, locked, result):
    sweep = result["sweep"]
    points = [working_point(locked, sweep, m) for m in METHODS]
    main = [dict(method="AcceptAll", rule="none", status="reference", q=None,
                 **result["start"]), *points]
    policies = [working_point(locked, sweep, "M2_K1"), points[-1]]
    pairs = list(differences(points, "K2"))
    for q in QS:
        pairs.extend(differences([r for r in sweep if r["q"] == q], "same_q"))
    table(path/"metrics.csv", main)
    table(path/"sweep.csv", sweep)
    table(path/"pairs.csv", pairs)
    table(path/"calibration.csv", policies)
    table(path/"candidates.csv", [dict(r, k1=r["krr"] >= e5.KRR_MIN-e5.EPS,
                                      **{"radius_"+c: v for c, v in zip(CLASSES, r["radii"])})
                                  for grid_rows in locked["grids"].values() for r in grid_rows])
    lines = ["# E7 · DoS / 42 · 冻结 C4", "",
             "两份测试集的来源编号、标签、预测、嵌入和 M2 判决已与 E5 逐条核对。"
             "全库取合并训练集的第 10 近邻，类内测试距离复用 E5。",
             "", "## E7-1 与 E7-2 · 全量测试", "",
             "AcceptAll 仅作起点。G1 全库全局阈值，G2 类内全局阈值，"
             "G3 全库逐类阈值，M2 类内逐类阈值。各方法按验证集 K2 独立选点。",
             "", "|方法|q|验证 FAR|验证 KRR|测试 FAR|测试 KRR|最低 CAR|限制类|DoS 拒识|误认攻击|正常放行|",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]

    def pct(r, k):
        return f"{r[k]:.2%}" if r.get(k) is not None else "—"

    for r in main:
        cells = [r["method"], str(r["q"] or ("无可行点" if r["status"] == "infeasible" else "—")),
                 *[pct(r, k) for k in ("val_far", "val_krr", "far", "krr", "min_car")],
                 r.get("limiting_class", "—")]
        for key, n in (("urr", "reject_n"), ("unknown_as_attack", "as_attack_n"),
                       ("unknown_pass", "pass_n")):
            cells.append(f"{r[n]:,} ({pct(r, key)})" if n in r else "—")
        lines.append("|"+"|".join(cells)+"|")
    for r in points:
        if r["q"] is None:
            lines += ["", f"{r['method']} 无可行点，表中验证值取最近候选 q={r['val_q']}。"
                      f"KRR 缺口 {100*r['krr_gap']:.5f}、FAR 超额 {100*r['far_gap']:.5f} 个百分点。"]
    lines += ["", "### 近邻配对差（左减右，百分点）", "",
              "|配对|正常放行|拒识|正常总误报|最低 CAR|已知保留|误认攻击|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for pair in pairs[:len(PAIRS)]:
        cells = [f"{pair[k+'_pp']:+.3f}" if k+"_pp" in pair else "—" for k in DELTAS]
        lines.append("|"+pair["contrast"]+"|"+"|".join(cells)+"|")
    lines += ["", "前两行改变检索范围，后两行改变阈值策略。"
              "实际测试误报率可能不同。五档同 q 比较及两侧验证可行性见 pairs.csv、sweep.csv。",
              "", "### 同分位数对照（左减右，百分点）", "",
              "|q|配对|左可行|右可行|正常放行|拒识|正常总误报|最低 CAR|已知保留|误认攻击|",
              "|---:|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for pair in pairs[len(PAIRS):]:
        cells = [str(pair["left_q"]), pair["contrast"]]
        cells.extend("是" if pair[side+"_feasible"] else "否" for side in ("left", "right"))
        cells.extend(f"{pair[k+'_pp']:+.3f}" for k in DELTAS)
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", "## E7-3 · M2 校准事后分析", "",
              "K1 要求验证 KRR ≥ 95%，K2 另要求验证 FAR ≤ 3%。两者均重算自 E5 候选并复核。",
              "", "|规则|可行 q|所选 q|验证 KRR|验证 FAR|测试 FAR|测试 KRR|DoS 拒识|DoS 放行|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in policies:
        cells = [r["rule"], r["feasible_q"], str(r["q"]),
                 *[pct(r, k) for k in ("val_krr", "val_far", "far", "krr", "urr", "unknown_pass")]]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", "|规则|"+"|".join(CLASSES)+"|", "|---|"+"---:|"*N]
    for r in policies:
        lines.append("|"+r["rule"]+"|"+"|".join(pct(r, "car_"+c) for c in CLASSES)+"|")
    lines += ["", "两规则选点相同，本次 FAR 约束未改变 M2 判决。" if policies[0]["q"] == policies[1]["q"]
              else "加入 FAR 约束改变了 M2 选点。两行使用相同测试距离，仅切换验证阈值。",
              "", "完整分母、正确接纳、逐类 CAR、AUROC 和 OSCR 见 metrics.csv 与 calibration.csv。"]
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, source, out, device, check=False):
    reference = e5_reference(source, fold, c4)
    cfg = e1.configuration(fold, device)
    model, best = fixed.restore(c4, "C4", cfg, device)
    print("Verified E0, C4, E5 and five M2 candidates:", fold.path, c4, source, flush=True)
    if check:
        val = forward(fold, "validation", model, device)
        require(classification(val["y"], val["pred"])["macro_f1"] == best["macro_f1"], "Bad C4")
        print("Preflight OK. No test arrays opened. Full validation replay runs at lock time.")
        return
    for root in (fold.path, c4, source):
        require(not out.resolve().is_relative_to(root.resolve()), "Use an independent output directory")
    lock, ev = out/"locked", out/"evaluation"
    if out.exists() and any(out.iterdir()) and not (lock/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    key = dict(cfg, c4=sha256(c4/"complete.json"), e5_summary=sha256(source/"summary/complete.json"),
               e5_code=sha256(Path(e5.__file__)), fixed_code=sha256(Path(fixed.__file__)),
               code=sha256(Path(__file__)), m=e5.M, inputs=[str(p.resolve()) for p in (fold.path, c4, source)])
    stage(lock, key, lambda p: calibrate(p, fold, model, best, device, reference))
    locked = read(lock/"boundaries.json")
    stage(ev, sha256(lock/"complete.json"), lambda p: evaluate(p, fold, model, device, source, locked))
    stage(out/"summary", sha256(ev/"complete.json"),
          lambda p: summarize(p, locked, read(ev/"results.json")))
    print("E7 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "c4", "e5"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data, c4, source = discover(e1.ROOT, args.data, args.c4, args.e5)
    execute(Fold(data), c4, source, args.output, torch.device("cuda"), args.check)
