"""Guard an E8 holdout without modifying the frozen DoS modules."""
from collections import Counter

import numpy as np

from common.checksums import sha256
from ..e0.source import EXTRA, FAMILIES, FEATURES, LABELS
from ..e1.storage import Fold, read
from ..e7.run import require

HOLDOUT = "PortScan"
SEED = 42


class HoldoutFold(Fold):
    def __init__(self, path, seed=SEED, holdout=HOLDOUT):
        self.holdout = holdout
        self.seed = seed
        self.path = path
        marker = read(path/"complete.json")
        self.identity = sha256(path/"complete.json")
        self.hashes = marker["sha256"]
        m = self.manifest = read(self.verified("split_manifest.json"))
        mapping = read(self.verified("label_mapping.json"))
        self.names = read(self.verified("feature_names.json"))
        self.classes = tuple(mapping["known"])
        self.subtypes = mapping["subtypes"]
        require((m["holdout"], m["seed"], m["feature_count"]) == (holdout, seed, 68)
                and marker["key"] == f"{m['source_key']}:{holdout}:{seed}"
                and self.names == FEATURES == read(self.verified("preprocessor.json"))["output"]
                and len(m["files"]) == 8, f"Expected E0 {holdout}/{seed}, 68 features")
        require(mapping["holdout"] == holdout and mapping["unknown"] == -1
                and self.classes == tuple(c for c in FAMILIES if c != holdout)
                and self.classes[0] == "Normal" and tuple(mapping["extra"]) == EXTRA
                and sorted(self.subtypes) == sorted(LABELS), "Incorrect E0 label mapping")
        sizes = Counter()
        for family, n in LABELS.values():
            sizes[family] += n
        splits = m["splits"]
        total = Counter()
        for s in ("train", "validation", "known_test"):
            counts = splits[s]["families"]
            require(set(counts) == set(self.classes) and min(counts.values()) > 0
                    and sum(counts.values()) == splits[s]["rows"], f"Bad known manifest: {s}")
            total.update(counts)
        require(total == {c: sizes[c] for c in self.classes}
                and splits["unknown_test"]["families"] == {holdout: sizes[holdout]}
                and splits["unknown_test"]["rows"] == sizes[holdout]
                and splits["extra_test"]["families"] == {c: sizes[c] for c in EXTRA}
                and splits["extra_test"]["rows"] == sum(sizes[c] for c in EXTRA),
                "Incorrect holdout or family counts")
        require(all(not row["before"] for row in m["shared_unique_values"].values()),
                "Known duplicate group leakage")
        self.omitted = {k: n for k, (c, n) in LABELS.items() if c == holdout}
        self.ids = {}
        self.groups = {}

    def load(self, name):
        require(name in ("train", "validation", "known_test", "unknown_test"), "Forbidden split")
        keys = ["X", "y", "file_id", "source_row", "subtype_id", "group"]
        if name != "train":
            keys.append("overlap_train_after")
        with np.load(self.verified(name+".npz"), allow_pickle=False) as z:
            data = {k: z[k] for k in keys}
        spec = self.manifest["splits"][name]
        n = spec["rows"]
        x, y, sub = data["X"], data["y"], data["subtype_id"]
        require(x.dtype == np.float32 and x.shape == (n, 68) and np.isfinite(x).all()
                and all(data[k].shape == (n,) for k in keys[1:]) and y.dtype.kind == "i"
                and sub.dtype.kind in "iu" and np.all((sub >= 0) & (sub < len(self.subtypes))),
                f"Malformed E0 split {name}")
        lookup = {c: i for i, c in enumerate(self.classes)}
        lookup[self.holdout] = -1
        truth = np.array([lookup.get(LABELS[s][0], -2) for s in self.subtypes])
        require(np.array_equal(y, truth[sub]) and
                all(int((y == lookup[c]).sum()) == v for c, v in spec["families"].items()),
                f"Label leakage or count mismatch in {name}")
        if name == "unknown_test":
            for label, count in self.omitted.items():
                require(int((sub == self.subtypes.index(label)).sum()) == count,
                        f"Incorrect holdout subtype count: {label}")
        if name != "train":
            require(data["overlap_train_after"].dtype == np.bool_, "Invalid overlap mask")
        f, r = data["file_id"], data["source_row"]
        require(f.dtype.kind in "iu" and r.dtype.kind in "iu" and np.all((f >= 0) & (f < 8))
                and np.all((r > 0) & (r <= 4294967295)), "Invalid source IDs")
        ids = np.unique((f.astype(np.uint64) << 32) | r.astype(np.uint64))
        require(len(ids) == n, f"Duplicate source in {name}")
        for other, prev in self.ids.items():
            if other != name:
                require(not np.intersect1d(prev, ids, assume_unique=True).size,
                        f"Shared source: {other}/{name}")
        self.ids[name] = ids
        group = data.pop("group")
        if name != "unknown_test":
            unique = np.unique(group)
            for other, prev in self.groups.items():
                if other != name:
                    require(not np.intersect1d(prev, unique, assume_unique=True).size,
                            f"Shared group: {other}/{name}")
            self.groups[name] = unique
        print(f"Verified {name}: {n:,}", flush=True)
        return data


# Compatibility with the original PortScan entry point.
PortFold = HoldoutFold
