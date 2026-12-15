"""Use the original 12-column split even if a flow has no usable packet intervals."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.research_2.full_dataset_scoring.run import EXPECTED_CSV_NAMES, FEATURES
from experiments.research_2.review import FeatureScaling

TIME = [f"{direction} IAT {stat}" for direction in ("Fwd", "Bwd")
        for stat in ("Total", "Mean", "Std", "Max", "Min")]
COLUMNS = FEATURES + TIME
DIRECTIONS = (("forward", 0, slice(12, 17)), ("backward", 6, slice(17, 22)))


def read_flows(root: Path):
    files = sorted(p for p in root.rglob("*") if p.is_file()
                   and p.name.lower() in EXPECTED_CSV_NAMES and "__MACOSX" not in p.parts)
    names = {p.name.lower() for p in files}
    if names != EXPECTED_CSV_NAMES or len(files) != len(names):
        raise ValueError(f"Expected a single set of 8 CSVs in {root}. Found {len(files)}. "
                         f"Missing: {sorted(EXPECTED_CSV_NAMES - names)}. Check for duplicate copies.")
    required = set(COLUMNS) | {"Label"}
    arrays, labels, audit = [], [], {}
    for path in files:
        print(f"Reading {path.name}", flush=True)
        frame = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace",
                            usecols=lambda col: col.strip() in required, low_memory=False)
        frame.columns = frame.columns.str.strip()
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        y = (frame.Label.astype("string").str.strip()
             .str.replace(r"\s*[\u2013\u2014\ufffd\x96]+\s*", " - ", regex=True).fillna(""))
        x = frame[COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        # Match the previous row filter exactly. Timing never changes split membership.
        keep = (np.isfinite(x[:, :12]).all(1) & (x[:, :12] >= 0).all(1)
                & y.ne("").to_numpy(dtype=bool))
        x = x[keep]
        counts = {"rows_read": len(frame), "rows_used": len(x), "rows_dropped": len(frame)-len(x)}
        for name, count, cols in DIRECTIONS:
            block = x[:, cols]
            corrupt = (~np.isfinite(block) | (block < 0)).any(axis=1)
            short = x[:, count] < 2
            counts[name + "_short"] = int(short.sum())
            counts[name + "_invalid_with_two_or_more"] = int((~short & corrupt).sum())
            block[short | corrupt] = np.nan
        audit[str(path.relative_to(root))] = counts
        arrays.append(x)
        labels.append(y[keep].to_numpy(dtype=str))
    return np.concatenate(arrays), np.concatenate(labels), audit


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    reference: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def split_rows(x: np.ndarray, labels: np.ndarray, seed: int) -> Split:
    normal = np.char.upper(labels) == "BENIGN"
    ids = np.flatnonzero(normal)
    # Original feature order, dtype, hash and validation permutation are significant.
    key = pd.DataFrame(x[ids, :12], dtype=np.float64)
    bucket = pd.util.hash_pandas_object(key, index=False).to_numpy() % 100
    train = ids[bucket < 60]
    val = ids[(bucket >= 60) & (bucket < 80)]
    test_normal = ids[bucket >= 80]
    if not len(train) or len(val) < 2 or not len(test_normal) or normal.all():
        raise ValueError("Need normal train/reference/calibration/test splits and attack rows.")
    order = np.random.default_rng(seed).permutation(len(val))
    half = len(val) // 2
    return Split(train, val[order[:half]], val[order[half:]],
                 np.concatenate([test_normal, np.flatnonzero(~normal)]))


def fit_scaling(train: np.ndarray) -> FeatureScaling:
    # Each timing group uses only Normal training rows with real observations.
    parts = [FeatureScaling.fit(train[:, :12])]
    for name, _, cols in DIRECTIONS:
        block = train[:, cols]
        good = np.isfinite(block).all(1)
        if not good.any():
            raise ValueError(f"No valid {name} IAT in normal training data.")
        parts.append(FeatureScaling.fit(block[good]))
    return FeatureScaling(np.concatenate([p.mean for p in parts]),
                          np.concatenate([p.scale for p in parts]))


def transform(rows: np.ndarray, scaling: FeatureScaling) -> np.ndarray:
    # Preserve NaNs until task-specific input imputation and target masking.
    return ((np.log1p(rows) - scaling.mean) / scaling.scale).astype(np.float32)
