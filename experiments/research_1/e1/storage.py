"""Verify E0 inputs when used, and publish completed E1 stages atomically."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common.checksums import sha256
from .metrics import CLASSES, N


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf-8")


def table(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


class Fold:
    def __init__(self, path):
        self.path = path
        marker = read(path/"complete.json")
        self.hashes = marker["sha256"]
        self.manifest = read(self.verified("split_manifest.json"))
        mapping = read(self.verified("label_mapping.json"))
        names = read(self.verified("feature_names.json"))
        pre = read(self.verified("preprocessor.json"))
        m = self.manifest
        if (m["seed"] != 42 or m["holdout"] != "DoS" or m["feature_count"] != 68
                or marker["key"] != m["source_key"]+":DoS:42"
                or mapping["known"] != list(CLASSES) or mapping["holdout"] != "DoS"
                or mapping["unknown"] != -1 or len(names) != 68 or names != pre["output"]
                or names[0] != "Destination Port"
                or names[-3:] != ["Protocol_0", "Protocol_6", "Protocol_17"]):
            raise ValueError("E1 requires the 68-dimensional DoS/42 E0 fold")
        self.names = names
        self.identity = sha256(path/"complete.json")

    def verified(self, name):
        p = self.path/name
        if sha256(p) != self.hashes[name]:
            raise ValueError(f"E0 checksum mismatch: {p}")
        return p

    def load(self, name):
        keys = ["X", "y", "file_id", "source_row"]
        if name != "train":
            keys.append("overlap_train_after")
        with np.load(self.verified(name+".npz"), allow_pickle=False) as data:
            batch = {k: data[k] for k in keys}
        x, y = batch["X"], batch["y"]
        split = self.manifest["splits"][name]
        n = split["rows"]
        if (x.shape != (n, 68) or x.dtype != np.float32 or not np.isfinite(x).all()
                or any(batch[k].shape != (n,) for k in keys[1:])
                or y.dtype.kind != "i" or not n
                or (name != "train" and batch["overlap_train_after"].dtype != np.bool_)):
            raise ValueError(f"Malformed E0 input: {name}")
        if name == "unknown_test":
            if not (y == -1).all() or split["families"] != {"DoS": n}:
                raise ValueError("Expected only held-out DoS")
        elif (not np.array_equal(np.unique(y), np.arange(N))
              or {c: int((y == i).sum()) for i, c in enumerate(CLASSES)} != split["families"]):
            raise ValueError(f"Known classes disagree with manifest: {name}")
        print(f"Verified E0 {name}: {n:,} x 68", flush=True)
        return batch


def inventory(folder):
    return {p.name: sha256(p) for p in sorted(folder.iterdir())
            if p.is_file() and p.name != "complete.json"}


def stage(path: Path, key, action):
    if path.exists():
        marker = read(path/"complete.json")
        if marker["key"] != key or marker["files"] != inventory(path):
            raise ValueError(f"Different run or modified outputs: {path}. Use a new --output.")
        print(f"Verified, skipping {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".work-") as tmp:
        folder = Path(tmp)
        action(folder)
        write(folder/"complete.json", dict(key=key, files=inventory(folder)))
        folder.rename(path)
    print(f"Complete {path}", flush=True)
