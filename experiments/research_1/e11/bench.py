"""Synchronized wall times for exact, resident-bank inference."""
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from ..e1.metrics import center_of, N
from ..e8_a.archive import require

METHODS = ("M0", "G1", "M2")
K = 10
BLOCK = 65536


def size(t):
    return t.numel()*t.element_size()


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def reset(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device)
    return None


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def build(method, z, y, device):
    """B1 uses all rows. A class bank is physically partitioned without a second full copy."""
    if method == "G1":
        arrays = [z]
    else:
        arrays = [z[y == i] for i in range(N)]
        if method == "M0":
            centers = [center_of(a) for a in arrays]
            require(all(c is not None for c in centers), "Undefined class center")
            arrays = [np.stack(centers)]
    return tuple(torch.as_tensor(a, device=device, dtype=torch.float64) for a in arrays)


def kth(q, bank, block=BLOCK):
    require(len(bank) >= K, "Insufficient rows for k=10")
    best = q.new_full((len(q), K), float("inf"))
    for x in bank.split(block):
        d = torch.cdist(q, x, compute_mode="use_mm_for_euclid_dist")
        part = d.topk(min(K, len(x)), largest=False, sorted=False).values
        del d
        best = torch.cat((best, part), 1).topk(K, largest=False, sorted=False).values
    return best.max(1).values


def search(method, bank, z, pred):
    q = z.double()
    if method == "M0":
        return torch.linalg.vector_norm(q-bank[0].index_select(0, pred), dim=1)
    if method == "G1":
        return kth(q, bank[0])
    require(method == "M2", "Unknown method")
    if len(q) == 1:
        return kth(q, bank[pred.item()])
    result = q.new_empty(len(q))
    for i, group in enumerate(bank):
        idx = (pred == i).nonzero(as_tuple=True)[0]
        if len(idx):
            # Disjoint indices. Avoid a nondeterministic CUDA scatter reduction.
            result[idx] = kth(q.index_select(0, idx), group)
    return result


def encode(model, x):
    logits, z = model(x)
    return F.normalize(z, dim=1), logits.argmax(1)


def infer(model, x, method, bank, radii):
    z, pred = encode(model, x)
    dist = search(method, bank, z, pred)
    return torch.where(dist <= radii.index_select(0, pred), pred, -1)


def measure(fn, inputs, device, warmup, repeats, single):
    """One synchronized call per latency observation, one sync pair per throughput pass."""
    for i in range(warmup):
        fn(*inputs[i % len(inputs)])
    base = reset(device)
    elapsed = []
    for _ in range(repeats):
        if not single:
            start = clock(device)
        for args in inputs:
            if single:
                start = clock(device)
            fn(*args)
            if single:
                elapsed.append(clock(device)-start)
        if not single:
            elapsed.append(clock(device)-start)
    high = peak(device)
    return elapsed, dict(peak_bytes=high, extra_bytes=high-base if high is not None else None)


def workload(model, x, method, bank, radii, options, expected):
    device = x.device
    timings, raw = [], []
    for batch in (1, options.batch):
        n = options.single if batch == 1 else len(x)
        chunks = list(x[:n].split(batch))
        # Validate actual timing shapes, outside the timed regions.
        encoded = [encode(model, chunk) for chunk in chunks]
        pred = torch.cat([p for _, p in encoded]).cpu().numpy()
        out = torch.cat([infer(model, chunk, method, bank, radii) for chunk in chunks]).cpu().numpy()
        mismatches = dict(pred_diff=int((pred != expected["pred"][:n]).sum()),
                          decision_diff=int((out != expected[method][:n]).sum()))
        for scope in ("search", "full"):
            if scope == "search":
                def fn(z, p):
                    return search(method, bank, z, p)
                inputs = encoded
            else:
                del encoded
                def fn(chunk):
                    return infer(model, chunk, method, bank, radii)
                inputs = [(chunk,) for chunk in chunks]
            elapsed, memory = measure(fn, inputs, device, options.warmup, options.repeats, batch == 1)
            ctx = dict(scope=scope, batch=batch)
            raw.extend(dict(**ctx, observation=i, elapsed_ns=t) for i, t in enumerate(elapsed))
            ms = np.array(elapsed)/1e6
            timings.append(dict(**ctx, n=n, median_ms=float(np.median(ms)),
                                p95_ms=float(np.percentile(ms, 95)) if batch == 1 else None,
                                rows_s=float(1000*n/np.median(ms)) if batch != 1 else None,
                                **memory, **mismatches))
    return timings, raw
