"""DoS/42 E1 metrics and known-only boundary calibration."""
from itertools import combinations

import numpy as np

CLASSES = ("Normal", "DDoS", "PortScan", "Brute Force", "Web Attack", "Bot")
N = len(CLASSES)
QS = (.95, .96, .97, .98, .99)
RULES = ("B4+K5", "B1+K2")


def ratio(a, b):
    return float(a / b) if b else None


def classification(y, pred):
    cm = np.bincount(N * y.astype(np.int64) + pred, minlength=N*N).reshape(N, N)
    rows = cm.sum(1)
    denom = rows + cm.sum(0)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(N), where=denom > 0)
    return dict(macro_f1=float(f1.mean()) if rows.min() else None,
                accuracy=ratio(cm.trace(), len(y)),
                **{f"recall_{c}": ratio(cm[i, i], rows[i]) for i, c in enumerate(CLASSES)})


def distance(z, center):
    return np.linalg.norm(z.astype(np.float64) - center, axis=1)


def center_of(z):
    mean = z.mean(axis=0, dtype=np.float64)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 1e-12 else None


def representation(y, z):
    # Descriptive statistics only. These centers are never used for decisions.
    intra, centers = {}, []
    for i, label in enumerate(CLASSES):
        rows = z[y == i]
        center = center_of(rows) if len(rows) else None
        if center is None:
            return dict(macro_intra=None, mean_inter=None, separation_ratio=None)
        centers.append(center)
        intra["intra_" + label] = float(distance(rows, center).mean())
    within = float(np.mean(list(intra.values())))
    between = float(np.mean([np.linalg.norm(a-b) for a, b in combinations(centers, 2)]))
    return dict(**intra, macro_intra=within, mean_inter=between,
                separation_ratio=ratio(between, within))


def known_rates(y, out):
    normal = y == 0
    rates = dict(known_n=len(y), krr=ratio((out >= 0).sum(), len(y)),
                 correct_accept=ratio((out == y).sum(), len(y)),
                 normal_reject=ratio((out[normal] == -1).sum(), normal.sum()),
                 far=ratio((out[normal] != 0).sum(), normal.sum()),
                 attack_pass=ratio((out[~normal] == 0).sum(), (~normal).sum()))
    car = {}
    for i, label in enumerate(CLASSES):
        n = int((y == i).sum())
        rates["n_" + label] = n
        if i:
            car[label] = ratio(((y == i) & (out == i)).sum(), n)
            rates["car_" + label] = car[label]
    worst = min(car, key=car.get) if None not in car.values() else None
    return dict(**rates, min_car=car.get(worst), limiting_class=worst)


def unknown_rates(out):
    return dict(unknown_n=len(out), urr=ratio((out == -1).sum(), len(out)),
                unknown_as_attack=ratio((out > 0).sum(), len(out)),
                unknown_pass=ratio((out == 0).sum(), len(out)))


def constraints(rates, rule):
    thresholds = [("krr", .95, True)]
    if rule == "B4+K5":
        thresholds += [("far", .03, False)] + [("car_"+c, .9, True) for c in CLASSES[1:]]
    elif rule == "B1+K2":
        thresholds.append(("normal_reject", .03, False))
    else:
        raise ValueError(rule)
    checks, failed = {}, []
    for key, limit, lower in thresholds:
        value = rates[key]
        gap = max(0., limit-value if lower else value-limit)
        checks["pass_"+key] = gap == 0
        checks["gap_"+key] = gap
        if gap:
            failed.append(f"{key}={value:.5f} {'<' if lower else '>'} {limit}")
    return dict(**checks, feasible=not failed, reason=", ".join(failed))


def decide(pred, distances, radii):
    return np.where(distances <= np.asarray(radii)[pred], pred, -1)


def calibrate(train, validation, rule):
    """Use true classes for estimation and predicted classes for decisions."""
    correct_only = rule == "B4+K5"
    centers, samples, counts, errors = [], [], {}, []
    for i, name in enumerate(CLASSES):
        subsets = []
        for split, data in (("train", train), ("validation", validation)):
            mask = data["y"] == i
            counts[f"{split}_total_{name}"] = int(mask.sum())
            if correct_only:
                mask &= data["pred"] == i
            counts[f"{split}_used_{name}"] = int(mask.sum())
            if not mask.any():
                errors.append(f"{split}/{name}: no eligible samples")
            subsets.append(data["z"][mask])
        tr, va = subsets
        if len(tr) and len(va):
            center = center_of(tr)
            if center is None:
                errors.append(f"{name}: no valid center")
                continue
            centers.append(center)
            samples.append(distance(va, center))
    selection = dict(rule=rule, **counts, q=None, status="unavailable", reason="; ".join(errors))
    if errors:
        return selection, [], None
    centers = np.stack(centers)
    pred = validation["pred"]
    distances = distance(validation["z"], centers[pred])
    candidates, frozen = [], None
    for q in QS:
        radii = [float(np.quantile(s, q, method="higher")) for s in samples]
        out = decide(pred, distances, radii)
        rates = known_rates(validation["y"], out)
        checks = constraints(rates, rule)
        candidates.append(dict(rule=rule, q=q, **rates, **checks,
                               **{"radius_"+c: r for c, r in zip(CLASSES, radii)}))
        if checks["feasible"] and frozen is None:
            selection.update(q=q, status="selected")
            frozen = dict(q=q, centers=centers.tolist(), radii=radii)
    if frozen is None:
        selection.update(status="infeasible", reason="q=0.99: "+candidates[-1]["reason"])
    return selection, candidates, frozen
