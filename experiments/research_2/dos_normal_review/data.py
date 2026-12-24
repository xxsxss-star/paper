"""Match 79-feature CSV rows to the frozen Gate 1 record coordinates."""

import hashlib

import numpy as np
import pandas as pd

from ..zhou_reproduction.data import ROWS_PER_CHUNK, columns_in_file
from ..zhou_reproduction.features import BASELINE_COLUMNS


RAW_FAMILIES = {
    "BENIGN": "Normal",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "DoS GoldenEye": "DoS",
    "DoS Hulk": "DoS",
    "DoS Slowhttptest": "DoS",
    "DoS slowloris": "DoS",
}


def record_keys(sample_ids, file_ids):
    def encode():
        for sample_id in sample_ids:
            name, record = sample_id.rsplit("::", 1)
            row = int(record)
            if not 0 < row < 2**32:
                raise ValueError(f"Invalid source record number in {sample_id}")
            yield (file_ids[name.lower()] << 32) | row

    return np.fromiter(encode(), dtype=np.uint64, count=len(sample_ids))


def read_matched_csv(paths, keys):
    """Keep every requested row, including non-finite numeric fields."""
    values = np.empty((len(keys), len(BASELINE_COLUMNS)), dtype=np.float32)
    labels = np.empty(len(keys), dtype="<U32")
    order = np.argsort(keys)
    sorted_keys = keys[order]
    if np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise ValueError("Duplicate source record in the CSV request.")
    audit = []
    for file_id, path in enumerate(paths):
        file_start = file_id << 32
        first, last = np.searchsorted(sorted_keys, [file_start, (file_id + 1) << 32])
        wanted = sorted_keys[first:last] - np.uint64(file_start)
        positions_in_output = order[first:last]
        header = columns_in_file(path)
        positions, columns = zip(*sorted((header.index(name), name)
                                         for name in (*BASELINE_COLUMNS, "Label")))
        consumed = 0
        left = 0
        print(f"Reading {path.name} ({len(wanted):,} selected rows)", flush=True)
        with pd.read_csv(path, usecols=list(positions), chunksize=ROWS_PER_CHUNK,
                         encoding="utf-8-sig", encoding_errors="replace", low_memory=False) as chunks:
            for chunk in chunks:
                right = np.searchsorted(wanted, consumed + len(chunk), side="right")
                if right > left:
                    selected = chunk.iloc[(wanted[left:right] - consumed - 1).astype(np.int64)]
                    selected.columns = columns
                    y = selected["Label"].astype("string").str.strip()
                    if not y.isin(RAW_FAMILIES).all():
                        raise ValueError(f"Unexpected CSV labels in {path.name}: {y[~y.isin(RAW_FAMILIES)].unique()}")
                    rows = positions_in_output[left:right]
                    values[rows] = selected.loc[:, list(BASELINE_COLUMNS)].apply(
                        pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                    labels[rows] = y.to_numpy()
                consumed += len(chunk)
                left = right
        if left != len(wanted):
            raise ValueError(f"Missing source records in {path}")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        audit.append({"file": path.name, "file_id": file_id, "sha256": sha, "matched_rows": int(left)})
    return values, labels, audit


def audit_alignment(raw, labels, cache_values, expected_families, feature_names):
    observed = pd.Series(labels).map(RAW_FAMILIES).to_numpy()
    np.testing.assert_array_equal(observed, expected_families, err_msg="Cache/CSV label mismatch")
    columns = [BASELINE_COLUMNS.index(name) for name in feature_names[:14]]
    for pos in range(0, len(raw), ROWS_PER_CHUNK):
        rows = slice(pos, pos + ROWS_PER_CHUNK)
        np.testing.assert_allclose(raw[rows][:, columns], cache_values[rows, :14],
                                   rtol=1e-6, atol=1e-7, err_msg="Cache/CSV feature mismatch")


def feature_hashes(values, columns=None):
    """Group equal feature vectors, including a common representation of missing values."""
    hashes = np.empty(len(values), dtype=np.uint64)
    for pos in range(0, len(values), ROWS_PER_CHUNK):
        rows = slice(pos, pos + ROWS_PER_CHUNK)
        batch = values[rows].copy() if columns is None else values[rows][:, columns]
        batch[~np.isfinite(batch)] = np.nan
        batch[batch == 0] = 0
        hashes[rows] = pd.util.hash_pandas_object(pd.DataFrame(batch), index=False).to_numpy()
    return hashes


def validation_halves(values, labels, common_columns, seed):
    hashes = feature_hashes(values, common_columns)
    # Assign each unique group once, keeping duplicate features on the same side.
    groups, inverses = np.unique(hashes, return_inverse=True)
    assigned = np.random.default_rng(seed).permutation(len(groups)) < len(groups) // 2
    v1 = assigned[inverses]
    for mask in (v1, ~v1):
        if set(labels[mask]) != set(labels):
            raise ValueError("Both validation halves must contain each known family.")
    return v1, ~v1
