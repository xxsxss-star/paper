"""Run the E1-D2 tree controls using only E0 train/validation and frozen E1 C4 predictions."""
import argparse
import os
import platform
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from common.checksums import sha256
from ..e1.metrics import CLASSES
from ..e1.storage import Fold, read, stage, table, write
from .diagnostics import BOT, confusion, measure, partitions, report
from .models import BETA, SEED, classifiers, training_weights

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOLD = Path("dos/seed_42")
DATA = ROOT / "data/research_1/e0_85_68d" / FOLD
C4 = ROOT / "outputs/research_1/e1_68d" / FOLD / "fit/C4"
OUTPUT = ROOT / "outputs/research_1/e1_d2_68d" / FOLD
SPLITS = ("train", "validation")


def load_inputs(fold, source):
    marker = read(source/"complete.json")
    key = marker["key"]
    if (key["arm"] != "C4" or key["seed"] != SEED or key["e0"] != fold.identity
            or key["features"] != fold.names or key["classes"] != list(CLASSES)
            or key["beta"] != BETA):
        raise ValueError("Expected E1 C4 for this exact E0 DoS/42 split")
    pre = read(fold.verified("preprocessor.json"))
    inputs = {}
    for split in SPLITS:
        data = fold.load(split)
        file = source/(split+"_features.npz")
        if sha256(file) != marker["files"][file.name]:
            raise ValueError(f"E1 checksum mismatch: {file}")
        with np.load(file, allow_pickle=False) as saved:
            for field in ("file_id", "source_row", "y"):
                if not np.array_equal(saved[field], data[field]):
                    raise ValueError(f"{split} E0/C4 {field} mismatch")
            data["C4"] = saved["pred"]
        confusion(data["y"], data["C4"])
        missing = fold.manifest["splits"][split]["missing_inputs"]
        masks = partitions(data["X"], fold.names, pre, missing)
        data["masks"] = masks
        inputs[split] = data
        short = masks["short"] & (data["y"] == BOT)
        print(f"{split} C4 short Bot: {int((data['C4'][short] == BOT).sum())}/{int(short.sum())}, "
              f"all Bot: {int((data['y'] == BOT).sum())}", flush=True)
    return inputs


def signature(fold, source, jobs, weights):
    files = [HERE/name for name in ("models.py", "diagnostics.py", "run.py", "__main__.py")]
    files += [HERE.parent/name for name in ("e1/metrics.py", "e1/storage.py", "legacy/C2/weights.py")]
    return dict(e0=fold.identity, c4=sha256(source/"complete.json"), seed=SEED,
                features=fold.names, classes=list(CLASSES), beta=BETA,
                weights=weights.tolist(), jobs=jobs, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                joblib=joblib.__version__, code={f.name: sha256(f) for f in files})


def evaluate(path, name, model, inputs, weights):
    start = monotonic()
    if model is not None:
        train = inputs["train"]
        print(f"Fitting {name} on {len(train['y']):,} rows ...", flush=True)
        model.fit(train["X"], train["y"], sample_weight=weights[train["y"]])
        joblib.dump(model, path/"model.joblib")
    rows, matrices = [], []
    for split, data in inputs.items():
        pred = data["C4"] if model is None else model.predict(data["X"])
        summary, counts = measure(data["y"], pred, data["C4"], data["masks"], split, name)
        rows.extend(summary)
        matrices.extend(counts)
        if model is not None:
            np.savez(path/(split+"_predictions.npz"), pred=pred.astype(np.int8),
                     y=data["y"], file_id=data["file_id"], source_row=data["source_row"])
        short = next(r for r in summary if r["group"] == "short")
        print(f"{name} {split} short Bot: {short['bot_correct']}/{short['bot_n']}", flush=True)
    write(path/"results.json", dict(metrics=rows, confusion=matrices))
    print(f"{name} elapsed {monotonic()-start:.1f}s", flush=True)


def summarize(path, out, names):
    rows, matrices = [], []
    for name in names:
        data = read(out/name/"results.json")
        rows.extend(data["metrics"])
        matrices.extend(data["confusion"])
    table(path/"metrics.csv", rows)
    table(path/"confusion.csv", matrices)
    (path/"report.md").write_text(report(rows), encoding="utf-8")


def execute(data=DATA, source=C4, out=OUTPUT, jobs=4, check=False):
    if jobs < 1:
        raise ValueError("--jobs must be a positive integer")
    fold = Fold(data)
    inputs = load_inputs(fold, source)
    weights = training_weights(inputs["train"]["y"])
    print(f"CPU, jobs={jobs}, scikit-learn={sklearn.__version__}, output={out}", flush=True)
    if check:
        print("Preflight OK. No training or output files.")
        return
    config = signature(fold, source, jobs, weights)
    arms = {"C4": None, **classifiers(jobs)}
    keys = {}
    for name in list(arms):
        model = arms.pop(name)
        params = model.get_params() if model is not None else {}
        key = dict(**config, model=name, params=params)
        # Random forests parallelize by tree. Avoid an extra nested OpenMP pool.
        with threadpool_limits(limits=jobs if name == "HGB" else 1):
            stage(out/name, key, lambda path: evaluate(path, name, model, inputs, weights))
        keys[name] = sha256(out/name/"complete.json")
        del model
    stage(out/"summary", keys, lambda path: summarize(path, out, keys))
    print("E1-D2 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate E0, C4 and row alignment only")
    parser.add_argument("--jobs", type=int, default=4, help="CPU parallelism for RF and HGB")
    parser.add_argument("--data", type=Path, default=DATA, help="E0 DoS/42 directory")
    parser.add_argument("--c4", type=Path, default=C4, help="E1 fit/C4 directory")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    os.umask(0o077)
    execute(args.data, args.c4, args.output, args.jobs, args.check)
