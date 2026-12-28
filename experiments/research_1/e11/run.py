"""Measure M0, G1 and M2 on the exact frozen inputs of E7 DoS/42."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import platform

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from common.checksums import sha256
from ..e1 import training, metrics
from ..e1.run import ROOT
from ..e1.storage import Fold, read, stage, table, write
from ..e8_a.archive import checked, digest, linked, require
from . import bench, report


def locate(root, e7):
    lock = e7/"locked"
    key = read(lock/"complete.json")["key"]
    require(key["m"] == bench.K and key["classes"] == list(metrics.CLASSES), "Expected DoS E7 k=10")
    linked(e7/"evaluation", digest(lock))
    paths = []
    for original, parent, pattern, suffix, expected in zip(
            key["inputs"], ("data", "outputs", "outputs"),
            ("split_manifest.json", "fit/C4/complete.json", "summary/complete.json"),
            ("", "", "summary"), (key["e0"], key["c4"], key["e5_summary"])):
        def candidates():
            yield Path(original)
            for marker in (root/parent/"research_1").rglob(pattern):
                yield marker.parent.parent if suffix else marker.parent
        match = next((p for p in candidates() if (p/suffix/"complete.json").is_file()
                      and digest(p/suffix) == expected), None)
        require(match is not None, f"Missing E7 input matching {original}")
        paths.append(match)
    path, fit, e5 = paths
    cfg = read(fit/"complete.json")["key"]
    require(cfg["arm"] == "C4" and cfg["e0"] == key["e0"] and cfg["classes"] == key["classes"],
            "Wrong C4 inputs")
    checked(fit, "best.pt")
    source = read(e5/"locked/complete.json")["key"]
    require(all(source[k] == key[k] for k in ("e0", "c4", "m")), "Wrong E5 inputs")
    linked(e5/"evaluation", digest(e5/"locked"))
    linked(e5/"summary", digest(e5/"evaluation"))
    old = read(checked(e5/"locked", "boundaries.json"))
    ref = read(checked(lock, "boundaries.json"))
    points = {"M0": old["M0"]}
    for method in ("G1", "M2"):
        q = ref["policies"][method]["q"]
        require(q is not None, f"No feasible E7 {method}")
        points[method], = [r for r in ref["grids"][method] if r["q"] == q]
    require(old["M2"]["q"] == points["M2"]["q"] and old["M2"]["radii"] == points["M2"]["radii"],
            "E5/E7 M2 mismatch")
    require(points["M0"]["status"] == "fixed", "No feasible E5 M0")
    return Fold(path), fit, e5, points


def samples(data, e5, e7, numerator, seed):
    batches, rates = {}, {m: {} for m in bench.METHODS}
    rng = np.random.default_rng(seed)
    for split in ("known_test", "unknown_test"):
        d = data.load(split)
        require(0 < numerator <= len(d["y"]), "Sample size exceeds split size")
        ids = rng.choice(len(d["y"]), size=numerator, replace=False)
        file = split+"_decisions.npz"
        with np.load(checked(e5/"evaluation", file)) as old, np.load(checked(e7/"evaluation", file)) as new:
            for k in ("file_id", "source_row", "y"):
                require(np.array_equal(old[k], d[k]) and np.array_equal(new[k], d[k]), "Source mismatch "+k)
            require(np.array_equal(old["pred"], new["pred"]) and
                    np.array_equal(old["M2_out"], new["M2_out"]), "E5/E7 prediction mismatch")
            expected = dict(pred=new["pred"][ids], file_id=d["file_id"][ids], source_row=d["source_row"][ids])
            for m in bench.METHODS:
                out = (old if m == "M0" else new)[m+"_out"]
                expected[m] = out[ids]
                if split == "known_test":
                    rates[m]["far"] = float((out[d["y"] == 0] != 0).mean())
                else:
                    rates[m]["unknown_pass"] = float((out == 0).mean())
            batches[split] = (d["X"][ids], expected)
    return batches, rates


def construct(model, train, device, method):
    z = training.infer(model, torch.as_tensor(train["X"], device=device))["z"]
    mid = bench.clock(device)
    bank = bench.build(method, z, train["y"], device)
    return bank, mid


@torch.inference_mode()
def benchmark(folder, data, fit, e5, points, e7, device, options, key):
    model = training.BaselineMLP(68, metrics.N).to(device).eval()
    model.load_state_dict(torch.load(fit/"best.pt", map_location=device, weights_only=True))
    train = data.load("train")
    counts = np.bincount(train["y"], minlength=metrics.N)
    require(min(counts) >= bench.K, "Insufficient reference rows")
    batches, rates = samples(data, e5, e7, options.rows, options.seed)
    builds, stats, raw, mix = [], [], [], []
    for split, (_, expected) in batches.items():
        np.savez(folder/(split+".npz"), **expected)
        for i, name in enumerate(metrics.CLASSES):
            mix.append(dict(split=split, label=name, train=int(counts[i]),
                            single=int((expected["pred"][:options.single] == i).sum()),
                            batch=int((expected["pred"] == i).sum())))
    for method in bench.METHODS:
        print(f"{method}: building reference bank", flush=True)
        radii = torch.tensor(points[method]["radii"], device=device, dtype=torch.float64)
        require(radii.shape == (metrics.N,) and torch.isfinite(radii).all().item(), "Invalid thresholds")
        for rep in range(-1, options.repeats):
            bench.reset(device)
            start = bench.clock(device)
            bank, mid = construct(model, train, device, method)
            end = bench.clock(device)
            if rep >= 0:
                builds.append(dict(method=method, repeat=rep, embedding_ms=(mid-start)/1e6,
                                   pack_ms=(end-mid)/1e6, total_ms=(end-start)/1e6,
                                   peak_bytes=bench.peak(device), rows=sum(map(len, bank)),
                                   bank_bytes=sum(map(bench.size, bank)), threshold_bytes=bench.size(radii)))
            if rep != options.repeats-1:
                del bank
        require(all(torch.isfinite(t).all().item() for t in bank), "Nonfinite bank")
        for split, (x, expected) in batches.items():
            print(f"{method}: {split}", flush=True)
            timing, observations = bench.workload(model, torch.as_tensor(x, device=device), method,
                                                  bank, radii, options, expected)
            stats.extend(dict(method=method, split=split, **r) for r in timing)
            raw.extend(dict(method=method, split=split, **r) for r in observations)
        del bank, radii
    for name, rows in (("build", builds), ("timing", stats), ("observations", raw), ("mix", mix)):
        table(folder/(name+".csv"), rows)
    model_bytes = sum(bench.size(v) for v in model.state_dict().values())
    write(folder/"inputs.json", key)
    report.publish(folder, options, key, builds, stats, rates, mix, model_bytes)


def execute(root, e7, output, device, options, check=False):
    require(options.rows >= options.single > 0 and options.batch > 1 and options.rows % options.batch == 0
            and options.warmup > 0 and options.repeats > 0, "Expected positive sizes and complete batches")
    data, fit, e5, points = locate(root, e7)
    for path in (data.path, fit, e5, e7):
        require(not output.resolve().is_relative_to(path.resolve()), "Use a separate output")
    print("DoS/42:", data.path, fit, e5, e7, flush=True)
    if check:
        for archive in (e5, e7):
            for split in ("known_test", "unknown_test"):
                checked(archive/"evaluation", split+"_decisions.npz")
        return
    key = dict(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
               python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
               numpy=np.__version__, k=bench.K, block=bench.BLOCK, params=vars(options),
               sources={str(p.resolve()): digest(p) for p in
                        (data.path, fit, e5/"evaluation", e7/"evaluation")},
               q={m: p["q"] for m, p in points.items()},
               code={p.name: sha256(p) for p in map(Path, (__file__, bench.__file__, report.__file__))})
    stage(output, key, lambda folder: benchmark(folder, data, fit, e5, points, e7, device, options, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--e7", type=Path, default=ROOT/"outputs/research_1/e7_68d/dos/seed_42")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--single", type=int, default=128)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    e7, out, check = (args.pop(k) for k in ("e7", "output", "check"))
    dest = out or ROOT/"outputs/research_1/e11_68d/dos/seed_42"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    os.umask(0o077)
    require(torch.cuda.is_available(), "E11 requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    execute(ROOT, e7, dest, torch.device("cuda"), argparse.Namespace(**args), check)
    if not check:
        print(dest/"report.md")
        print((dest/"report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
