"""Read the original 85-column export. Column numbers below are one-based."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = ("Normal", "DoS", "DDoS", "PortScan", "Brute Force", "Web Attack", "Bot")
EXTRA = ("Infiltration", "Heartbleed")
# Original label -> (family, number of records in the reference export).
LABELS = {
    "BENIGN": ("Normal", 2273097),
    "DoS Hulk": ("DoS", 231073),
    "DoS GoldenEye": ("DoS", 10293),
    "DoS slowloris": ("DoS", 5796),
    "DoS Slowhttptest": ("DoS", 5499),
    "DDoS": ("DDoS", 128027),
    "PortScan": ("PortScan", 158930),
    "FTP-Patator": ("Brute Force", 7938),
    "SSH-Patator": ("Brute Force", 5897),
    "Web Attack - Brute Force": ("Web Attack", 1507),
    "Web Attack - XSS": ("Web Attack", 652),
    "Web Attack - Sql Injection": ("Web Attack", 21),
    "Bot": ("Bot", 1966),
    "Infiltration": ("Infiltration", 36),
    "Heartbleed": ("Heartbleed", 11),
}
HEADER = """Flow ID, Source IP, Source Port, Destination IP, Destination Port, Protocol, Timestamp, Flow Duration, Total Fwd Packets, Total Backward Packets,Total Length of Fwd Packets, Total Length of Bwd Packets, Fwd Packet Length Max, Fwd Packet Length Min, Fwd Packet Length Mean, Fwd Packet Length Std,Bwd Packet Length Max, Bwd Packet Length Min, Bwd Packet Length Mean, Bwd Packet Length Std,Flow Bytes/s, Flow Packets/s, Flow IAT Mean, Flow IAT Std, Flow IAT Max, Flow IAT Min,Fwd IAT Total, Fwd IAT Mean, Fwd IAT Std, Fwd IAT Max, Fwd IAT Min,Bwd IAT Total, Bwd IAT Mean, Bwd IAT Std, Bwd IAT Max, Bwd IAT Min,Fwd PSH Flags, Bwd PSH Flags, Fwd URG Flags, Bwd URG Flags, Fwd Header Length, Bwd Header Length,Fwd Packets/s, Bwd Packets/s, Min Packet Length, Max Packet Length, Packet Length Mean, Packet Length Std, Packet Length Variance,FIN Flag Count, SYN Flag Count, RST Flag Count, PSH Flag Count, ACK Flag Count, URG Flag Count, CWE Flag Count, ECE Flag Count, Down/Up Ratio, Average Packet Size, Avg Fwd Segment Size, Avg Bwd Segment Size, Fwd Header Length,Fwd Avg Bytes/Bulk, Fwd Avg Packets/Bulk, Fwd Avg Bulk Rate, Bwd Avg Bytes/Bulk, Bwd Avg Packets/Bulk,Bwd Avg Bulk Rate,Subflow Fwd Packets, Subflow Fwd Bytes, Subflow Bwd Packets, Subflow Bwd Bytes,Init_Win_bytes_forward, Init_Win_bytes_backward, act_data_pkt_fwd, min_seg_size_forward,Active Mean, Active Std, Active Max, Active Min,Idle Mean, Idle Std, Idle Max, Idle Min, Label"""
COLUMNS = [s.strip() for s in HEADER.split(",")]
BEHAVIOR = [5, *range(8, 37), *range(41, 62), 70, 72, *range(73, 85)]
INPUT_COLUMNS = [*BEHAVIOR, 6]  # Raw protocol last, for one-hot encoding.
NUMERIC_COLUMNS = [5, 6, *range(8, 85)]
PROTOCOLS = (0, 6, 17)
FEATURES = [COLUMNS[i-1] for i in BEHAVIOR] + [f"Protocol_{p}" for p in PROTOCOLS]
ZERO = (38, 40, *range(63, 69))
DUPLICATE = {37: 51, 39: 56, 62: 41, 69: 9, 71: 10}
META = (1, 2, 3, 4, 5, 7)  # Keep a copy of Destination Port for traceability.
N = sum(size for _, size in LABELS.values())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def normalize_label(label):
    label = re.sub(r"\s+", " ", label.strip())
    return re.sub(r"^Web Attack\s*[-–—�]\s*", "Web Attack - ", label)


def fingerprints(values):
    """Stable 128-bit identifiers of fixed-width, canonical numeric rows."""
    buf = memoryview(np.ascontiguousarray(values)).cast("B")
    size = values.shape[1] * values.itemsize
    return np.fromiter((hashlib.blake2b(buf[i:i+size], digest_size=16).digest()
                        for i in range(0, len(buf), size)), dtype="S16", count=len(values))


def scan(path: Path):
    """Also reject short records, which pandas otherwise silently pads."""
    sha = hashlib.sha256()
    encoding = "utf-8-sig"
    hashes = []
    empty = 0
    with path.open("rb") as stream:
        header = stream.readline()
        sha.update(header)
        names = [s.strip() for s in header.decode("utf-8-sig").split(",")]
        if names != COLUMNS:
            raise ValueError(f"{path}: expected exact TrafficLabelling 85-column header")
        for line_no, line in enumerate(stream, 1):
            sha.update(line)
            if not line.strip(b", \r\n\t"):
                empty += 1
                continue
            if line.count(b",") != 84:
                raise ValueError(f"{path}: data row {line_no}: expected 85 columns")
            if not line.isascii():
                try:
                    line.decode("utf-8")
                except UnicodeDecodeError:
                    encoding = "cp1252"
            hashes.append(hashlib.blake2b(line.rstrip(b"\r\n"), digest_size=16).digest())
    return (dict(file=path.name, sha256=sha.hexdigest(), bytes=path.stat().st_size,
                 encoding=encoding, rows=len(hashes), empty=empty),
            np.asarray(hashes, dtype="S16"))


def clean(frame):
    """Convert a non-empty frame, numbered 1..85. Missing and negative are distinct."""
    cols = NUMERIC_COLUMNS
    try:
        x = frame[cols].to_numpy(dtype=np.float64, copy=True)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric field in data rows {frame.index[0]+1}.."
                         f"{frame.index[-1]+1}: {exc}") from exc
    for i in ZERO:
        if np.any(x[:, cols.index(i)] != 0):
            raise ValueError(f"Expected constant zero at column {i}")
    for i, j in DUPLICATE.items():
        if not np.array_equal(x[:, cols.index(i)], x[:, cols.index(j)], equal_nan=True):
            raise ValueError(f"Columns {i}, {j} are not identical in this export")
    stats = {}
    duration = x[:, cols.index(8)]
    bad_duration = ~np.isfinite(duration) | (duration < 0)
    for j, col in enumerate(cols):
        v = x[:, j]
        nan, inf = np.isnan(v), np.isinf(v)
        neg = (v < 0) & np.isfinite(v)
        v[nan | inf | neg] = np.nan
        if col in (21, 22, 43, 44):
            v[bad_duration] = np.nan
        if col == 5:
            v[(v > 65535) | (v != np.floor(v))] = np.nan
        if col == 6:
            v[~np.isin(v, PROTOCOLS)] = np.nan
        v[v == 0] = 0.0  # canonicalize signed zero before grouping
        stats[col] = dict(nan=int(nan.sum()), infinite=int(inf.sum()), negative=int(neg.sum()),
                          missing_after=int(np.isnan(v).sum()))
    kept = x[:, [cols.index(i) for i in INPUT_COLUMNS]]
    return kept, stats


@dataclass
class Dataset:
    values: np.ndarray  # cleaned numeric inputs followed by raw protocol
    family: np.ndarray
    groups: np.ndarray
    raw_rows: np.ndarray
    meta: dict
    source: np.ndarray
    row: np.ndarray
    subtype: np.ndarray
    audit: dict


def load(directory: Path, out: Path, *, chunk_size=50000):
    files = sorted(directory.glob("*.csv"))
    if len(files) != 8:
        raise ValueError(f"{directory}: expected 8 CSV files, found {len(files)}")
    values = np.empty((N, len(INPUT_COLUMNS)), dtype="<f8", order="F")
    source = np.empty(N, np.uint8)
    rows = np.empty(N, np.uint32)
    subtype = np.empty(N, np.uint8)
    raw = np.empty(N, dtype="S16")
    groups = np.empty(N, dtype="S16")
    meta = {name: np.empty(N, np.uint64) for name in ("flow_id", "source_ip", "destination_ip", "date")}
    totals = {i: Counter() for i in NUMERIC_COLUMNS}
    counts, protocols = Counter(), Counter()
    records, missing_rows, start = [], 0, 0
    minima = np.full(len(INPUT_COLUMNS), np.inf)
    maxima = np.full(len(INPUT_COLUMNS), -np.inf)
    metadata = out / "metadata.csv.gz"
    for fi, path in enumerate(files):
        print(f"Reading {fi+1}/8 {path.name}", flush=True)
        info, raw_hashes = scan(path)
        if start + len(raw_hashes) > N:
            raise ValueError("Too many records. Check for duplicate input files.")
        raw[start:start+len(raw_hashes)] = raw_hashes
        before = start
        reader = pd.read_csv(path, header=0, names=list(range(1, 86)), encoding=info["encoding"],
                             chunksize=chunk_size, skip_blank_lines=False, float_precision="round_trip",
                             dtype={i: str for i in (*META, 85)}, keep_default_na=False,
                             na_values=["", "NaN", "nan", "NAN"])
        with reader:
            for frame in reader:
                frame = frame.dropna(how="all")
                if frame.empty:
                    continue
                labels = frame[85].fillna("").str.strip()
                mapping = {name: normalize_label(name) for name in labels.unique()}
                canonical = labels.map(mapping)
                invalid = ~canonical.isin(LABELS)
                if invalid.any():
                    idx = invalid[invalid].index[0]
                    raise ValueError(f"{path}: invalid label at data row {idx+1}: {labels[idx]!r}")
                counts.update(canonical.value_counts().to_dict())
                end = start + len(frame)
                block = slice(start, end)
                source[block] = fi
                rows[block] = frame.index.to_numpy() + 1
                subtype[block] = canonical.map({k: i for i, k in enumerate(LABELS)})
                clean_x, stats = clean(frame)
                for col, values_stat in stats.items():
                    totals[col].update(values_stat)
                missing_rows += int(np.isnan(clean_x).any(axis=1).sum())
                minima = np.minimum(minima, np.fmin.reduce(clean_x, axis=0, initial=np.inf))
                maxima = np.maximum(maxima, np.fmax.reduce(clean_x, axis=0, initial=-np.inf))
                protocols.update({str(k): int(v) for k, v in frame[6].value_counts(dropna=False).items()})
                values[block] = clean_x
                groups[block] = fingerprints(clean_x.astype("<f8", copy=False))
                for key, series in zip(meta, (frame[1], frame[2], frame[4],
                                              frame[7].str.split(" ", n=1).str[0])):
                    meta[key][block] = pd.util.hash_pandas_object(series, index=False).to_numpy()
                side = frame[[*META, 85]].copy()
                side.columns = [COLUMNS[i-1] for i in [*META, 85]]
                side.insert(0, "source_row", rows[block])
                side.insert(0, "source_file", path.name)
                side["family"] = canonical.map({k: v[0] for k, v in LABELS.items()})
                side.to_csv(metadata, mode="a", header=start == 0, index=False,
                            compression={"method": "gzip", "compresslevel": 1})
                start = end
        if start - before != info["rows"]:
            raise ValueError(f"{path}: parsed row count disagrees with raw scan")
        records.append(info)
    expected = {key: v[1] for key, v in LABELS.items()}
    if counts != expected:
        raise ValueError(f"Label counts differ from reference: observed {counts}, expected {expected}")
    family = np.asarray([(FAMILIES + EXTRA).index(v[0]) for v in LABELS.values()], np.uint8)[subtype]
    audit = dict(files=records, rows=start, empty=sum(i["empty"] for i in records),
                 labels=dict(counts), protocols=dict(protocols), feature_names=FEATURES,
                 raw_columns=COLUMNS, numeric={str(i): dict(v) for i, v in totals.items()},
                 input_columns=INPUT_COLUMNS, feature_count=len(FEATURES),
                 constant_inputs=[k for k, lo, hi in zip(INPUT_COLUMNS, minima, maxima) if lo == hi],
                 empty_inputs=[k for k, lo in zip(INPUT_COLUMNS, minima) if not np.isfinite(lo)],
                 rows_with_missing_input=missing_rows, checked_zero=ZERO, checked_equal=DUPLICATE,
                 family_counts={k: int((family == i).sum()) for i, k in enumerate(FAMILIES + EXTRA)})
    write_json(out / "source_audit.json", audit)
    return Dataset(values, family, groups, raw, meta, source, rows, subtype, audit)
