"""E5: compare single-centre, multi-centre and kNN support domains on frozen C4.

All three drawings are built and calibrated on known train/validation data only, under
one shared rule (smallest quantile with validation known retention >= 95% and validation
normal false-alarm <= 3%, the E3-2 K2 rule). Test sets open only after every boundary
is locked in locked/boundaries.json.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from common.checksums import sha256
from ..e1 import fixed95 as fixed
from ..e1 import run as e1
from ..e1.metrics import (CLASSES, N, QS, center_of, classification, distance,
                          representation, unknown_rates)
from ..e1.storage import Fold, read, stage, table, write

C4 = e1.OUTPUT/"fit/C4"
OUTPUT = e1.ROOT/"outputs/research_1/e5_68d/dos/seed_42"
METHODS = ("M0", "M1", "M2")
M = 10  # neighbours, fixed a priori from the known-only E4 diagnostics
KS = (2, 4, 8)  # candidate centre counts per class for M1
ARI_MIN, SHARE_MIN = .90, .05  # known-only stability gates for splitting a class
KRR_MIN, FAR_MAX = .95, .03  # shared calibration rule, evaluated on validation only
TAIL = .02  # farthest validation fraction inspected by the label audit
CLUSTER_LIMIT = 50_000  # training rows used to fit each KMeans, the E4 cap
SEED = 42
EPS = 1e-9


def sample(x, limit, rng):
    return x if len(x) <= limit else x[rng.permutation(len(x))[:limit]]


@torch.inference_mode()
def kth(train, query, device, k=None, block=65536, batch=1024):
    """Exact Euclidean k-th nearest distance from every query row to the train rows."""
    k = M if k is None else k
    if not len(query):
        return np.zeros(0)
    if len(train) < k:
        raise ValueError(f"need at least {k} training rows, got {len(train)}")
    x = torch.as_tensor(train, device=device, dtype=torch.float64)
    queries = torch.as_tensor(query, device=device, dtype=x.dtype)
    out = []
    for i, q in enumerate(queries.split(batch), 1):
        best = q.new_full((len(q), k), float("inf"))
        for part in x.split(block):
            d = torch.cdist(q, part, compute_mode="use_mm_for_euclid_dist")
            top = d.topk(min(k, len(part)), largest=False, sorted=False).values
            del d
            best = torch.cat((best, top), dim=1).topk(k, largest=False, sorted=False).values
        out.append(best.max(1).values)
        if i % 32 == 0:
            print(f"kNN: {min(i*batch, len(query)):,}/{len(query):,}", flush=True)
    return torch.cat(out).cpu().numpy()


def nearest_centres(rows, centres):
    """Chordal-nearest among unit centres equals argmax of the dot product."""
    index = rows.astype(np.float64) @ centres.T
    index = index.argmax(1)
    return index, distance(rows, centres[index])


def train_groups(train):
    groups, errors = {}, []
    for i, label in enumerate(CLASSES):
        rows = train["z"][train["y"] == i]
        if not len(rows):
            errors.append(f"train/{label}: no samples")
        groups[i] = rows
    counts = {f"train_total_{label}": int(len(groups[i])) for i, label in enumerate(CLASSES)}
    return groups, counts, errors


def fit_m0(groups):
    centres = []
    for i in range(N):
        c = center_of(groups[i]) if len(groups[i]) else None
        if c is None:
            return None, f"class {CLASSES[i]} has no usable training centre"
        centres.append(c)
    centres = np.stack(centres)

    def score(data, use):
        return np.zeros(len(data["y"]), np.int64), distance(data["z"], centres[data[use]])

    return dict(ngroups=[1]*N, score=score, centres=centres), ""


def fit_m1(groups, val):
    rng = np.random.default_rng(SEED)
    centres_by_class, selection = [], []
    for i, label in enumerate(CLASSES):
        tr = groups[i].astype(np.float64)
        mean = center_of(tr) if len(tr) else None
        truth = val["z"][val["y"] == i].astype(np.float64)
        if mean is None or not len(truth):
            return None, f"class {label} cannot be split or calibrated"
        rows = sample(tr, CLUSTER_LIMIT, rng)
        chosen, centres = 1, mean.reshape(1, -1)
        tried = []
        for k in KS:
            models, labels = [], []
            ok = True
            for seed in (SEED, SEED+1):
                km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(rows)
                cs = [center_of(c.reshape(1, -1)) for c in km.cluster_centers_]
                if any(c is None for c in cs):
                    ok = False
                    break
                models.append(np.stack(cs))
                labels.append(nearest_centres(truth, models[-1])[0])
            if not ok:
                tried.append(dict(k=k, ari=None, min_val_share=None, passed=False))
                continue
            ari = float(adjusted_rand_score(labels[0], labels[1]))
            share = min(int((l == g).sum())/len(truth) for l in labels for g in range(k))
            passed = ari >= ARI_MIN and share >= SHARE_MIN
            tried.append(dict(k=k, ari=ari, min_val_share=share, passed=passed))
            if passed:
                used = set(int(x) for x in labels[0])
                if len(used) != k:
                    tried[-1]["passed"] = False
                    continue
                chosen, centres = k, models[0]
                break
        centres_by_class.append(centres)
        selection.append(dict(label=label, k=chosen, tried=tried))

    def score(data, use):
        g = np.zeros(len(data["y"]), np.int64)
        d = np.zeros(len(data["y"]))
        z = data["z"]
        for i in range(N):
            rows = np.where(np.asarray(data[use]) == i)[0]
            if len(rows):
                gi, di = nearest_centres(z[rows], centres_by_class[i])
                g[rows], d[rows] = gi, di
        return g, d

    return dict(ngroups=[len(c) for c in centres_by_class], score=score,
                centres=centres_by_class, selection=selection), ""


def fit_m2(groups, device):
    sizes = [len(groups[i]) for i in range(N)]
    if min(sizes) < M:
        return None, f"a class has fewer than {M} training rows"

    def score(data, use):
        d = np.zeros(len(data["y"]))
        for i in range(N):
            rows = np.where(np.asarray(data[use]) == i)[0]
            if len(rows):
                d[rows] = kth(groups[i], data["z"][rows].astype(np.float64), device)
        return np.zeros(len(data["y"]), np.int64), d

    return dict(ngroups=[1]*N, score=score, sizes=sizes), ""


def build_domains(fold, model, device):
    train, val = embed(fold, "train", model, device), embed(fold, "validation", model, device)
    groups, counts, errors = train_groups(train)
    domains = {}
    domains["M0"], e0 = fit_m0(groups)
    domains["M1"], e1err = fit_m1(groups, val)
    domains["M2"], e2err = fit_m2(groups, device)
    errors += [e for e in (e0, e1err, e2err) if e]
    return train, val, groups, counts, domains, errors


def offsets_of(domain):
    return np.cumsum([0]+list(domain["ngroups"]))


def radii_at(q, labels, groups_true, dist_true, ngroups):
    key = offsets_of(dict(ngroups=ngroups))[np.asarray(labels)] + np.asarray(groups_true)
    radii = []
    for k in range(int(np.cumsum([0]+list(ngroups))[-1])):
        rows = dist_true[key == k]
        if not len(rows):
            return None
        radii.append(float(np.quantile(rows, q, method="higher")))
    return radii


def feasible(rates):
    return (rates["krr"] is not None and rates["krr"] >= KRR_MIN - EPS
            and rates["far"] is not None and rates["far"] <= FAR_MAX + EPS)


def calibrate(name, domain, val, counts):
    gt, dt = domain["score"](val, "y")
    gp, dp = domain["score"](val, "pred")
    offsets = offsets_of(domain)
    candidates, locked = [], None
    for q in QS:
        radii = radii_at(q, val["y"], gt, dt, domain["ngroups"])
        if radii is None:
            return dict(method=name, status="unavailable", ngroups=list(domain["ngroups"]),
                        reason=f"q={q}: an own-class group has no validation rows",
                        counts=counts, candidates=candidates)
        radius = np.asarray(radii)[offsets[val["pred"]]+gp]
        out = np.where(dp <= radius, val["pred"], -1)
        rates = fixed.acceptance(val["y"], out)
        ok = feasible(rates)
        candidates.append(dict(q=q, feasible=bool(ok), **rates))
        if ok and locked is None:
            locked = dict(method=name, status="fixed", reason="", q=q,
                          ngroups=list(domain["ngroups"]), radii=radii, counts=counts,
                          candidates=candidates,
                          selection=domain.get("selection"),
                          validation={k: rates[k] for k in
                                      ("krr", "correct_accept", "far", "normal_reject")})
    if locked is None:
        last = candidates[-1]
        return dict(method=name, status="infeasible", ngroups=list(domain["ngroups"]),
                    reason=f"q={QS[-1]}: krr={last['krr']}, far={last['far']}",
                    counts=counts, candidates=candidates, selection=domain.get("selection"))
    return locked


def apply_locked(domain, locked, data):
    offsets = offsets_of(domain)
    g, d = domain["score"](data, "pred")
    radius = np.asarray(locked["radii"])[offsets[np.asarray(data["pred"])]+g]
    return d, radius, d-radius, np.where(d <= radius, np.asarray(data["pred"]), -1)


def audit(val, m0, groups, device):
    _, d_true = m0["score"](val, "y")
    z = val["z"].astype(np.float64)
    summaries, rows = [], []
    for i, label in enumerate(CLASSES):
        own = np.where(val["y"] == i)[0]
        if not len(own):
            continue
        tail = max(1, int(np.ceil(len(own)*TAIL)))
        idx = own[np.argsort(-d_true[own])[:tail]]
        own_k = kth(groups[i], z[idx], device)
        other = {j: kth(groups[j], z[idx], device) for j in range(N) if j != i}
        best_other = np.array([min(other[j][r] for j in other) for r in range(len(idx))])
        best_class = [CLASSES[min(other, key=lambda j: other[j][r])] for r in range(len(idx))]
        closer = best_other < own_k
        for r, row in enumerate(idx):
            rows.append(dict(label=label, source_row=int(val["source_row"][row]),
                             file_id=int(val["file_id"][row]),
                             center_distance=float(d_true[row]), own_knn=float(own_k[r]),
                             best_other_class=best_class[r], best_other_knn=float(best_other[r]),
                             closer_elsewhere=bool(closer[r]),
                             overlap_train_after=bool(val["overlap_train_after"][row])))
        summaries.append(dict(label=label, n_val=len(own), n_tail=len(idx),
                              tail_distance_min=float(d_true[idx].min()),
                              tail_distance_max=float(d_true[idx].max()),
                              median_own_knn=float(np.median(own_k)),
                              median_best_other_knn=float(np.median(best_other)),
                              closer_elsewhere=float(closer.mean()),
                              tail_overlap=sum(bool(val["overlap_train_after"][r]) for r in idx)))
    return dict(tail=TAIL, m=M, summary=summaries, rows=rows)


def freeze(fold, model, best, device):
    train, val, groups, counts, domains, errors = build_domains(fold, model, device)
    if classification(val["y"], val["pred"])["macro_f1"] != best["macro_f1"]:
        raise ValueError("Validation Macro-F1 differs from original E1 C4")
    if errors:
        raise ValueError("Cannot build the three domains: "+"; ".join(errors))
    locked = {name: calibrate(name, domains[name], val, counts) for name in METHODS}
    for name in METHODS:
        print(f"{name} {locked[name]['status']} q={locked[name].get('q')} "
              f"{locked[name]['reason']}", flush=True)
    locked["audit"] = audit(val, domains["M0"], groups, device)
    return locked


def embed(fold, split, model, device):
    data = fold.load(split)
    return e1.embed(model, torch.as_tensor(data.pop("X"), device=device), data)


def evaluate(path, fold, model, best, domains, locked, device):
    if locked.get("status") == "unavailable":
        raise ValueError("Cannot evaluate an unavailable domain build: "+locked["reason"])
    known, unknown = [embed(fold, s, model, device) for s in ("known_test", "unknown_test")]
    for split, data in (("known_test", known), ("unknown_test", unknown)):
        for name in METHODS:
            if locked[name]["status"] != "fixed":
                continue
            assert domains[name]["ngroups"] == locked[name]["ngroups"]
            d, radius, score, out = apply_locked(domains[name], locked[name], data)
            data.update({name+"_distance": d, name+"_radius": radius,
                         name+"_score": score, name+"_out": out})
        np.savez(path/(split+"_decisions.npz"), **data)
    rows, clf = [], []
    for subset in fixed.SUBSETS:
        km, um = (slice(None), slice(None)) if subset == "all" else (
            ~known["overlap_train_after"], ~unknown["overlap_train_after"])
        y, pred = known["y"][km], known["pred"][km]
        clf.append(dict(arm="C4", subset=subset, n=len(y), best_epoch=best["epoch"],
                        val_macro_f1=best["macro_f1"], **classification(y, pred),
                        **representation(y, known["z"][km])))
        for name in METHODS:
            b = locked[name]
            row = dict(arm="C4", subset=subset, method=name, q=b.get("q"),
                       status=b["status"], reason=b["reason"])
            if b["status"] == "fixed":
                row.update(fixed.acceptance(y, known[name+"_out"][km]))
                row.update(unknown_rates(unknown[name+"_out"][um]))
                row.update(fixed.ranking(known[name+"_score"][km], unknown[name+"_score"][um],
                                         pred == y))
            rows.append(row)
    write(path/"results.json", dict(classifications=clf, rows=rows))


def summarize(path, locked, result):
    rows, clf = result["rows"], result["classifications"]
    table(path/"metrics.csv", rows)
    table(path/"classification.csv", clf)
    table(path/"validation.csv", [dict(method=m, q=locked[m].get("q"), status=locked[m]["status"],
                                       reason=locked[m]["reason"], **locked[m].get("validation", {}))
                                  for m in METHODS])
    table(path/"candidates.csv", [dict(method=m, **c) for m in METHODS
                                  for c in locked[m].get("candidates", [])])
    selection = next((locked[m].get("selection") for m in METHODS if locked[m].get("selection")), None)
    if selection:
        table(path/"clusters.csv", [dict(label=s["label"], chosen_k=s["k"], tried_k=t["k"],
                                         ari=t["ari"], min_val_share=t["min_val_share"],
                                         passed=t["passed"])
                                    for s in selection for t in s["tried"]])
    audit_block = locked["audit"]
    table(path/"audit_summary.csv", audit_block["summary"])
    table(path/"audit_rows.csv", audit_block["rows"])
    fmt = lambda v: "—" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v))
    lines = ["# E5 · 原始 C4 · DoS / seed 42 · 支持域画法对比", "",
             f"三种画法共享同一批 C4 训练嵌入与分类预测，统一按已知校准规则选最小可行分位数："
             f"验证集已知保留率 ≥ {KRR_MIN:.0%} 且验证集正常总误报 ≤ {FAR_MAX:.0%}（即 E3-2 的 K2 规则）。",
             "- M0：单中心（B1 全部训练样本均值），半径取本类验证距离分位数。",
             f"- M1：每类多中心，k 从 {KS} 取最小满足两随机种子（{SEED}/{SEED+1}, n_init=3）在验证集上"
             f" ARI ≥ {ARI_MIN} 且最小簇占比 ≥ {SHARE_MIN} 的值，否则退回单中心。",
             f"- M2：邻居法，距离为到预测类训练样本第 {M} 近邻的欧氏距离（m 依 E4 已知诊断预先固定）。",
             "异常分数为组距离减组半径，越大越异常；全部边界锁定后才读取测试集。"
             "M0 为锚点，seed 42 应与 E3-2 K2 选点一致（q=0.97，测试 far≈3.03%，DoS 拒识≈83.01%）。", ""]

    def section(title, records, columns):
        lines.extend(["## "+title, "", "| 方法 | "+" | ".join(columns)+" |",
                      "|---|"+"---:|"*len(columns)])
        for row in records:
            lines.append("| "+row["method"]+" | "+" | ".join(fmt(row.get(key)) for key in columns.values())+" |")
        lines.append("")

    section("验证集选点（仅已知数据）",
            [dict(method=m, q=locked[m].get("q"), status=locked[m]["status"],
                  **locked[m].get("validation", {})) for m in METHODS],
            {"分位数": "q", "状态": "status", "已知保留": "krr", "正常总误报": "far"})
    for subset, title in zip(fixed.SUBSETS, ("全量测试", "排除与训练集变换后重合的样本")):
        section(title, [r for r in rows if r["subset"] == subset],
                {"已知保留": "krr", "正确接纳": "correct_accept", "正常总误报": "far",
                 "最差类CAR": "min_car", "DoS 拒识": "urr", "DoS 误认攻击": "unknown_as_attack",
                 "DoS 正常放行": "unknown_pass", "AUROC": "auroc", "OSCR": "oscr"})
    fixed_rows = [r for r in rows if r["subset"] == "all" and r["status"] == "fixed"]
    if fixed_rows:
        lines += ["## 各类正确接纳率（全量测试）", "", "| 方法 | "+" | ".join(CLASSES)+" |",
                  "|---|"+"---:|"*len(CLASSES)]
        for row in fixed_rows:
            cells = [fmt(row.get("car_Normal"))] + [fmt(row.get("car_"+c)) for c in CLASSES[1:]]
            lines.append("| "+row["method"]+" | "+" | ".join(cells)+" |")
    lines += ["", "## 远样本标签审计（仅验证集）", "",
              f"每类取 M0 中心距离最远的 {TAIL:.0%} 验证样本，比较其到本类训练集的第 {M} 近邻距离与到其他类的最小值。"
              "“更像别类”比例高提示脏标签；审计不改变任何边界，明细见 audit_rows.csv。", "",
              "| 类别 | 验证样本 | 审计样本 | 尾部距离区间 | 中位本类kNN | 中位别类kNN | 更像别类 | 尾部重合数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in audit_block["summary"]:
        lines.append(f"| {s['label']} | {s['n_val']} | {s['n_tail']} | "
                     f"{s['tail_distance_min']:.4f}–{s['tail_distance_max']:.4f} | "
                     f"{s['median_own_knn']:.6f} | {s['median_best_other_knn']:.6f} | "
                     f"{s['closer_elsewhere']:.6f} | {s['tail_overlap']} |")
    lines.append("")
    for m in METHODS:
        if locked[m]["status"] != "fixed":
            lines.append(f"- {m} 未锁定：{locked[m]['status']}，{locked[m]['reason']}")
    if locked.get("status") == "unavailable":
        lines.append(f"- 本轮不可比：{locked['reason']}")
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(fold, c4, out, device, check=False):
    cfg = e1.configuration(fold, device)
    model, best = fixed.restore(c4, "C4", cfg, device)
    print(f"Verified {c4/'best.pt'}, epoch {best['epoch']}, {cfg['device']}", flush=True)
    if check:
        freeze(fold, model, best, device)
        print("Preflight OK. Test sets unopened. No results written.")
        return
    for root in (fold.path, c4, e1.OUTPUT, fixed.OUTPUT):
        if out.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("Use an independent --output outside E0 and E1")
    lock = out/"locked"
    if out.exists() and any(out.iterdir()) and not (lock/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    key = dict(e0=fold.identity, c4=sha256(c4/"complete.json"), methods=list(METHODS),
               rule=f"krr>={KRR_MIN},far<={FAR_MAX}", m=M, ks=list(KS), tail=TAIL,
               arri_min=ARI_MIN, share_min=SHARE_MIN, seed=SEED,
               code=sha256(Path(__file__)), fixed95=sha256(Path(fixed.__file__)),
               source=cfg["source"],
               **{k: cfg[k] for k in ("python", "torch", "numpy", "cuda", "device")})
    stage(lock, key, lambda p: write(p/"boundaries.json", freeze(fold, model, best, device)))
    locked = read(lock/"boundaries.json")
    evaluation = out/"evaluation"
    domains = None
    if not (evaluation/"complete.json").is_file():
        *_, domains, errors = build_domains(fold, model, device)
        if errors:
            raise ValueError("; ".join(errors))
    stage(evaluation, sha256(lock/"complete.json"),
          lambda p: evaluate(p, fold, model, best, domains, locked, device))
    stage(out/"summary", sha256(evaluation/"complete.json"),
          lambda p: summarize(p, locked, read(evaluation/"results.json")))
    print("E5 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=e1.DATA)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(Fold(args.data), args.c4, args.output, torch.device("cuda"), args.check)


if __name__ == "__main__":
    main()
