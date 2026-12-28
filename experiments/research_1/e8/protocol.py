"""Calibration and evaluation with class names from the active fold."""
import numpy as np

from ..e1 import metrics
from ..e1.fixed95 import ranking
from ..e7 import run as e7
from ..e7_4 import run as fine

MAIN = ("M0", "MSP", *fine.METHODS)
PAIRS = fine.PAIRS


def verdict(data, row):
    if row["method"] == "AcceptAll":
        return data["pred"], None
    if row["method"] != "M0":
        return e7.verdict(data, row)
    score = data["center"] - np.asarray(row["radii"])[data["pred"]]
    return np.where(score <= 0, data["pred"], -1), score


def rates(y, out, classes):
    normal = y == 0
    rates = dict(known_n=len(y), retained=int((out >= 0).sum()), correct_n=int((y == out).sum()),
                 false_alarms=int((out[normal] != 0).sum()), attack_pass_n=int((out[~normal] == 0).sum()),
                 normal_reject_n=int((out[normal] < 0).sum()), normal_as_attack_n=int((out[normal] > 0).sum()))
    rates.update(krr=rates["retained"]/len(y), correct_accept=rates["correct_n"]/len(y),
                 far=rates["false_alarms"]/int(normal.sum()), attack_pass=rates["attack_pass_n"]/int((~normal).sum()))
    for i, c in enumerate(classes):
        mask = y == i
        n, hits = int(mask.sum()), int((out[mask] == i).sum())
        rates.update({"n_"+c: n, "correct_n_"+c: hits, "car_"+c: metrics.ratio(hits, n)})
    worst = min(classes[1:], key=lambda c: rates["car_"+c]) if all(
        rates["n_"+c] for c in classes[1:]) else None
    return dict(rates, limiting_class=worst, min_car=rates["car_"+worst] if worst else None)


def coarse(val, method, classes):
    if method == "M0":
        groups = [val["center_true"][val["y"] == i] for i in range(len(classes))]
    elif method == "MSP":
        groups = [val["msp"]]
    else:
        scope, by_class = e7.METHODS[method]
        d = val["local_true" if scope == "local" else scope]
        groups = [d[val["y"] == i] for i in range(len(classes))] if by_class else [d]
    rows = []
    for q in metrics.QS:
        radii = [float(np.quantile(g, q, method="higher")) for g in groups]
        row = dict(method=method, q=q, radii=radii if len(groups)>1 else radii*len(classes))
        out, _ = verdict(val, row)
        r = rates(val["y"], out, classes)
        rows.append(dict(row, val_krr=r["krr"], val_far=r["far"], val_min_car=r["min_car"],
                         val_correct_accept=r["correct_accept"]))
    return rows


def pick(rows, rule):
    policy = e7.select([dict(q=r["q"], krr=r["val_krr"], far=r["val_far"]) for r in rows], rule)
    q = policy["q"]
    best = next(r for r in rows if r["q"] == (q if q is not None else policy["closest"]["q"]))
    a, b = e7.gaps(best["val_krr"], best["val_far"], rule)
    return dict(best, rule=rule, q=q, val_q=best["q"], feasible_q=policy["feasible_q"],
                status="fixed" if q is not None else "infeasible", krr_gap=a, far_gap=b)


def flat(row, classes):
    return {**{k: v for k, v in row.items() if k != "radii"},
            **{"radius_"+c: v for c, v in zip(classes, row.get("radii", []))}}


def calibrate(val, classes):
    grids = {m: coarse(val, m, classes) for m in MAIN}
    primary = [dict(method="AcceptAll", rule="none", status="reference", q=None)]
    primary.extend(pick(grids[m], "K2") for m in MAIN)
    calibration = [pick(grids["M2"], "K1"), primary[-1]]
    dense = {m: fine.validation_grid(val, m) for m in fine.METHODS}
    for m, rows in dense.items():
        anchors = {r["q"]: r for r in rows}
        for row in grids[m]:
            e7.require(all(row[k] == anchors[row["q"]][k] for k in ("radii", "val_krr", "val_far")),
                       f"Grid disagreement: {m}")
    budgets = [fine.select(dense[m], b) for b in fine.BUDGETS for m in fine.METHODS]
    return dict(main=primary, calibration=calibration, budgets=budgets, grids=grids), dense


def measure(known, unknown, row, classes):
    result = flat(row, classes)
    if row["status"] == "infeasible":
        return result, None, None
    ko, ks = verdict(known, row)
    uo, us = verdict(unknown, row)
    result.update(rates(known["y"], ko, classes))
    result.update(metrics.unknown_rates(uo), reject_n=int((uo < 0).sum()),
                  pass_n=int((uo == 0).sum()), as_attack_n=int((uo > 0).sum()))
    if ks is not None:
        result.update(ranking(ks, us, known["pred"] == known["y"]))
    return result, ko, uo


def compare(rows, outputs, classes, budget=None):
    by_name = {row["method"]: row for row in rows}
    for left, right in PAIRS:
        a, b = by_name[left], by_name[right]
        ok = a["q"] is not None and b["q"] is not None
        diff = dict(budget=budget, contrast=left+"-"+right, left_q=a["q"], right_q=b["q"],
                    status="fixed" if ok else "unavailable")
        if ok:
            for key in (*e7.DELTAS, "correct_accept", "val_far", "val_krr", "attack_pass"):
                diff[key+"_pp"] = 100*(a[key]-b[key])
            for key in ("pass_n", "reject_n", "as_attack_n", "false_alarms", "retained",
                        "correct_n", "attack_pass_n"):
                diff[key+"_delta"] = a[key]-b[key]
            for c in classes:
                diff["correct_n_delta_"+c] = a["correct_n_"+c]-b["correct_n_"+c]
                diff["car_pp_"+c] = 100*(a["car_"+c]-b["car_"+c])
            old, new = outputs[right], outputs[left]
            diff.update(left_limit=a["limiting_class"], right_limit=b["limiting_class"],
                        pass_to_reject=int(((old == 0) & (new == -1)).sum()),
                        reject_to_pass=int(((old == -1) & (new == 0)).sum()))
            e7.require(diff["reject_to_pass"]-diff["pass_to_reject"] == diff["pass_n_delta"],
                       "Paired pass counts disagree")
        yield diff
