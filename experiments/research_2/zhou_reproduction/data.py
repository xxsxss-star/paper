"""Read the complete CSVs and reconstruct the sample counts of paper Table 1."""

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler

from .features import BASELINE_COLUMNS, METADATA_COLUMNS


CSV_STEMS = (
    "Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours",
    "Thursday-WorkingHours-Morning-WebAttacks", "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-PortScan",
    "Friday-WorkingHours-Afternoon-DDos",
)
CSV_FILES = {f"{stem}.pcap_iscx.csv".lower() for stem in CSV_STEMS}
TABLE1 = {
    "train": {"normal": 371_749, "attack": 0},
    "validation": {"normal": 514_091, "attack": 177_535},
    "test": {"normal": 771_853, "attack": 265_586},
}
ROWS_PER_CHUNK = 100_000


@dataclass
class Flows:
    values: np.ndarray
    labels: np.ndarray
    source_rows: np.ndarray
    files: list[dict]

    @property
    def is_normal(self) -> np.ndarray:
        return self.labels == "BENIGN"


def discover_csvs(root: Path) -> list[Path]:
    paths = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.name.lower() in CSV_FILES and "__MACOSX" not in p.parts)
    found = {path.name.lower() for path in paths}
    if found != CSV_FILES or len(paths) != len(CSV_FILES):
        raise ValueError(f"Expected one copy of each of the 8 GeneratedLabelledFlows CSVs in {root}. "
                         f"Found {len(paths)} files. Missing filenames: {sorted(CSV_FILES - found)}")
    return paths


def columns_in_file(path: Path) -> list[str]:
    # Text readers can decode beyond the header into legacy Web Attack labels.
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        header = [name.strip() for name in next(csv.reader(stream), [])]
    required = (*BASELINE_COLUMNS, *METADATA_COLUMNS, "Label")
    if len(header) != 85 or header.count("Fwd Header Length") != 2 or set(header) != set(required):
        missing, unexpected = set(required) - set(header), set(header) - set(required)
        raise ValueError(f"{path.name}: expected the 85-column CSV with duplicate Fwd Header Length. "
                         f"Got {len(header)} columns. Missing: {sorted(missing)}. "
                         f"Unexpected: {sorted(unexpected)}.")
    return header


def read_flows(root: Path) -> Flows:
    matrices, labels, coordinates, audit = [], [], [], []
    for file_id, path in enumerate(discover_csvs(root)):
        header = columns_in_file(path)
        # Read positions so the duplicate Fwd Header Length is unambiguous.
        names_by_position = sorted((header.index(name), name) for name in (*BASELINE_COLUMNS, "Label"))
        positions, names = zip(*names_by_position)
        read = kept = 0
        dropped_by_label: dict[str, int] = {}
        print(f"Reading {path.name}", flush=True)
        with pd.read_csv(path, usecols=list(positions), chunksize=ROWS_PER_CHUNK,
                         encoding="utf-8-sig", encoding_errors="replace", low_memory=False) as chunks:
            for frame in chunks:
                frame.columns = names
                y = (frame["Label"].astype("string").str.strip()
                     .str.replace(r"\s*[\u2013\u2014\uFFFD\x96]+\s*", " - ", regex=True).fillna(""))
                y = y.mask(y.str.upper().eq("BENIGN"), "BENIGN")
                x = frame.loc[:, list(BASELINE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
                matrix = x.to_numpy(dtype=np.float32)
                valid = np.isfinite(matrix).all(axis=1) & y.ne("").to_numpy(dtype=bool)
                records = (np.flatnonzero(valid) + read + 1).astype(np.uint32)
                matrices.append(matrix[valid])
                labels.append(y[valid].to_numpy(dtype=object))
                coordinates.append(np.column_stack((np.full(len(records), file_id, dtype=np.uint32),
                                                    records)))
                read += len(frame)
                kept += len(records)
                for label, count in y[~valid].value_counts().items():
                    label = label or "(empty label)"
                    dropped_by_label[label] = dropped_by_label.get(label, 0) + int(count)
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for part in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(part)
        audit.append({"file_id": file_id, "file": str(path.relative_to(root)), "sha256": sha.hexdigest(),
                      "rows_read": read, "rows_used": kept, "rows_dropped": read - kept,
                      "dropped_by_label": dropped_by_label})
    return Flows(np.concatenate(matrices), np.concatenate(labels), np.concatenate(coordinates), audit)


def split_rows(labels: np.ndarray, seed: int, counts: dict = TABLE1) -> dict[str, np.ndarray]:
    # Table 1 publishes counts only. Sample Normal rows by seeded permutation,
    # and preserve the proportions of original attack labels where possible.
    normal_rows = np.flatnonzero(labels == "BENIGN")
    attack_rows = np.flatnonzero(labels != "BENIGN")
    normal_needed = sum(count["normal"] for count in counts.values())
    attack_needed = sum(count["attack"] for count in counts.values())
    if len(normal_rows) < normal_needed or len(attack_rows) < attack_needed:
        raise ValueError(f"Table 1 needs {normal_needed:,} valid Normal and {attack_needed:,} valid attack "
                         f"rows. Found {len(normal_rows):,} Normal and {len(attack_rows):,} attack. "
                         "Use the complete GeneratedLabelledFlows export.")
    order = np.random.default_rng(seed).permutation(normal_rows)[:normal_needed]
    normal_train, normal_val, normal_test = np.split(
        order, [counts["train"]["normal"], counts["train"]["normal"] + counts["validation"]["normal"]])
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=counts["validation"]["attack"],
                                      test_size=counts["test"]["attack"], random_state=seed)
    attack_val, attack_test = next(splitter.split(attack_rows, labels[attack_rows]))
    return {"train": np.sort(normal_train),
            "validation": np.sort(np.r_[normal_val, attack_rows[attack_val]]),
            "test": np.sort(np.r_[normal_test, attack_rows[attack_test]])}


def scale_splits(values: np.ndarray, indices: dict[str, np.ndarray]):
    # Fit Min-Max on normal training rows and apply those parameters unchanged.
    scaler = MinMaxScaler()
    train = indices["train"]
    for start in range(0, len(train), ROWS_PER_CHUNK):
        scaler.partial_fit(values[train[start:start + ROWS_PER_CHUNK]])
    splits = {}
    for name, ids in indices.items():
        matrix = np.empty((len(ids), values.shape[1]), dtype=np.float32)
        for start in range(0, len(ids), ROWS_PER_CHUNK):
            block = slice(start, start + ROWS_PER_CHUNK)
            matrix[block] = scaler.transform(values[ids[block]])
        splits[name] = matrix
    return scaler, splits
