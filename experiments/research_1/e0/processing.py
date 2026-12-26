"""Group-stratified assignment, train-only preprocessing and held-out audits."""
from __future__ import annotations

import numpy as np

from .source import BEHAVIOR, FEATURES, INPUT_COLUMNS, PROTOCOLS

KNOWN = ("train", "validation", "known_test")
RATIOS = np.array([.70, .15, .15])


def split_groups(groups, y, seed):
    """Known rows only. Allocate joint-label and large groups, then fill by class.

    Greedy assignment uses remaining fractions of class totals to avoid treating
    a rare class as negligible. Small pure groups are randomly permuted and cut
    by cumulative row count. Never split a group to achieve an exact quota.
    """
    rng = np.random.default_rng(seed)
    keys, first, inverse, size = np.unique(
        groups, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    labels = y[first]
    mixed = np.zeros(len(keys), bool)
    mixed[inverse[labels[inverse] != y]] = True
    total = np.bincount(y)
    if np.any(total == 0):
        raise ValueError("Known labels must be contiguous and nonempty")
    target = RATIOS[:, None] * total
    remaining = target.copy()
    assignment = np.full(len(keys), -1, np.int8)
    big = mixed | (size > np.maximum(1, np.minimum(256, total[labels] * .01)))
    big_ids = np.flatnonzero(big)
    if len(big_ids):
        selected = big[inverse]
        local = np.searchsorted(big_ids, inverse[selected])
        n = len(total)
        hist = np.bincount(local*n + y[selected], minlength=len(big_ids)*n).reshape(-1, n)
        order = rng.permutation(len(big_ids))
        weight = (hist / total).max(axis=1)
        for j in order[np.argsort(-weight[order], kind="stable")]:
            scores = (remaining / total) @ (hist[j] / total)
            winner = rng.choice(np.flatnonzero(scores == scores.max()))
            assignment[big_ids[j]] = winner
            remaining[winner] -= hist[j]
    for k in range(len(total)):
        ids = rng.permutation(np.flatnonzero(~big & (labels == k)))
        if not len(ids):
            continue
        quota = np.maximum(0, remaining[:, k])
        bounds = np.cumsum(quota / quota.sum() * size[ids].sum())[:-1]
        midpoint = np.cumsum(size[ids]) - .5 * size[ids]
        assignment[ids] = np.searchsorted(bounds, midpoint, side="right")
    if np.any(assignment < 0):
        raise RuntimeError("Unassigned duplicate group")
    parts = assignment[inverse]
    for i, name in enumerate(KNOWN):
        if len(np.unique(y[parts == i])) != len(total):
            raise ValueError(f"{name}: missing known class after grouping, inspect group sizes")
    summary = dict(unique_groups=len(keys), duplicate_groups=int((size > 1).sum()),
                   extra_duplicate_rows=len(y)-len(keys), largest_group=int(size.max()),
                   conflicting_groups=int(mixed.sum()), conflicting_rows=int(size[mixed].sum()))
    return parts, summary


def fit(x, train):
    """Return JSON-compatible statistics for the ordered numeric features."""
    if x.ndim != 2 or x.shape[1] != len(INPUT_COLUMNS):
        raise ValueError(f"Expected {len(INPUT_COLUMNS)} cleaned columns")
    params = []
    for j, column in enumerate(BEHAVIOR):
        vals = x[train, j]
        v = vals[np.isfinite(vals)]
        binary = 50 <= column <= 57 and np.isin(v, (0, 1)).all()
        kind = "binary" if binary else "log1p_zscore"
        if len(v) == 0 or v.max() == v.min():
            params.append(dict(name=FEATURES[j], kind="constant" if len(v) else "missing",
                               fill=float(v[0]) if len(v) else 0., mean=0., scale=1.))
            continue
        if binary:
            fill = float(2 * np.count_nonzero(v) > len(v))
            mean, std = 0., 1.
        else:
            fill = float(np.median(v))
            vals[~np.isfinite(vals)] = fill
            values = np.log1p(vals)
            mean, std = float(values.mean()), float(values.std())
            if std == 0:
                kind, std = "constant", 1.
        params.append(dict(name=FEATURES[j], kind=kind, fill=fill, mean=mean, scale=std))
    return dict(fields=params, protocols=list(PROTOCOLS), output=FEATURES)


def transform(x, params):
    """Apply frozen statistics to cleaned rows (numeric fields + raw protocol)."""
    if (x.ndim != 2 or x.shape[1] != len(INPUT_COLUMNS) or params["output"] != FEATURES
            or [item["name"] for item in params["fields"]] != FEATURES[:len(BEHAVIOR)]
            or list(params["protocols"]) != list(PROTOCOLS)):
        raise ValueError(f"Expected {len(INPUT_COLUMNS)} cleaned fields and the E0 output schema")
    out = np.zeros((len(x), len(FEATURES)), dtype="<f4")
    for j, item in enumerate(params["fields"]):
        kind = item["kind"]
        if kind in ("constant", "missing"):
            continue
        v = np.where(np.isfinite(x[:, j]), x[:, j], item["fill"])
        if kind == "log1p_zscore":
            v = (np.log1p(v) - item["mean"]) / item["scale"]
        elif not np.isin(v, (0, 1)).all():
            raise ValueError(f"Unexpected non-binary value for {item['name']}")
        out[:, j] = v
    out[:, len(BEHAVIOR):] = x[:, -1:] == params["protocols"]
    if not np.isfinite(out).all():
        raise ValueError("Non-finite E0 output")
    out[out == 0] = 0.
    return out
