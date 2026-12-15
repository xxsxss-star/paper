"""Normal-only calibration and paired, per-record comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd

from experiments.research_2.full_dataset_scoring.scoring import class_result, overall_result
from experiments.research_2.review import threshold_at_budget


def calibrate(scores, budget):
    params = {}
    for method, values in scores.items():
        valid = np.isfinite(values)
        if not valid.any():
            raise ValueError(f"{method}: no scoreable normal calibration samples.")
        threshold = threshold_at_budget(values[valid], budget)
        alarms = int((values[valid] > threshold).sum())
        params[method] = dict(threshold=threshold, available=int(valid.sum()),
                              validation_fpr=alarms / len(values),
                              validation_fpr_on_available=alarms / int(valid.sum()))
    return params


def rate(flags, mask):
    return float(flags[mask].mean()) if mask.any() else None


def evaluate(labels, scores, params):
    normal = np.char.upper(labels) == "BENIGN"
    attack_labels = sorted(set(labels[~normal]))
    attacks = {name: labels == name for name in attack_labels}
    other = ~normal & (labels != "DDoS") & ~np.char.startswith(labels, "DoS ")
    groups = {"Normal": normal, **attacks}
    flags, per_class, overall = {}, [], []
    for method, values in scores.items():
        p = params[method]
        valid = np.isfinite(values)
        alerts = valid & (values > p["threshold"])
        flags[method] = alerts
        rows = []
        for name, mask in groups.items():
            is_normal = name == "Normal"
            row = class_result(method, name, is_normal, alerts[mask])
            row.update(scoreable=int(valid[mask].sum()), coverage=float(valid[mask].mean()),
                       alarm_rate_on_scoreable=rate(alerts, valid & mask))
            rows.append(row)
        per_class.extend(rows)
        total = overall_result(method, rows, p["threshold"], p["validation_fpr"])
        total.update(normal_coverage=float(valid[normal].mean()),
                     attack_coverage=float(valid[~normal].mean()),
                     fpr_on_scoreable=rate(alerts, valid & normal),
                     detection_on_scoreable=rate(alerts, valid & ~normal),
                     detection_without_ddos=rate(alerts, ~normal & (labels != "DDoS")),
                     detection_without_dos_ddos=rate(alerts, other),
                     attacks_without_dos_ddos=int(other.sum()))
        overall.append(total)

    pairs = []
    for left, right in combinations(flags, 2):
        if not (left.startswith("T") or right.startswith("T")):
            continue
        a, b = flags[left], flags[right]
        common = np.isfinite(scores[left]) & np.isfinite(scores[right])
        for name, mask in {**groups, "All attacks": ~normal, "Without DoS/DDoS": other}.items():
            ix = common & mask
            pairs.append(dict(left=left, right=right, label=name, rows=int(mask.sum()),
                              both=int((mask & a & b).sum()), neither=int((mask & ~a & ~b).sum()),
                              left_only=int((mask & a & ~b).sum()), right_only=int((mask & ~a & b).sum()),
                              common_scoreable=int(ix.sum()),
                              common_left_only=int((ix & a & ~b).sum()),
                              common_right_only=int((ix & ~a & b).sum())))
    return pd.DataFrame(per_class), pd.DataFrame(overall), pd.DataFrame(pairs)
