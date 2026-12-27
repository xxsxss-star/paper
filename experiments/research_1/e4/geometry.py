"""Unit-sphere geometry in the original 64 dimensions. No projection is used here."""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from ..e1.metrics import center_of, distance

K = 10
Q = .97
SEED = 42


def sample(x, limit, rng):
    return x if len(x) <= limit else x[rng.choice(len(x), limit, replace=False)]


@torch.inference_mode()
def kth(train, query, device, block=65536, batch=1024):
    """Exhaustive Euclidean kNN. Merge block minima, never allocate the full matrix."""
    if len(train) < K:
        raise ValueError(f"At least {K} training rows required")
    x = torch.as_tensor(train, device=device, dtype=torch.float64)
    result = []
    queries = torch.as_tensor(query, device=device, dtype=x.dtype)
    for i, q in enumerate(queries.split(batch), 1):
        best = q.new_full((len(q), K), float("inf"))
        for part in x.split(block):
            d = torch.cdist(q, part, compute_mode="use_mm_for_euclid_dist")
            top = d.topk(min(K, len(part)), largest=False, sorted=False).values
            del d
            best = torch.cat((best, top), dim=1).topk(K, largest=False, sorted=False).values
        result.append(best.max(1).values)
        if i % 32 == 0:
            print(f"kNN: {min(i*batch, len(query)):,}/{len(query):,}", flush=True)
    return torch.cat(result).cpu().numpy()


def probes(center, radii, rng):
    """Keep chord length fixed while randomizing direction in the tangent plane."""
    v = rng.normal(size=(len(radii), len(center)))
    v -= (v @ center)[:, None]*center
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cosine = np.clip(1-radii[:, None]**2/2, -1, 1)
    return cosine*center + np.sqrt(1-cosine**2)*v


def nearest(x, centers):
    ids = (x @ centers.T).argmax(axis=1)
    return ids, distance(x, centers[ids])


def clustering(train, val, center, rng):
    # Bound fitting cost. Freeze each trial on training data before scoring validation.
    fit = sample(train, 50000, rng).astype(np.float64)
    base = distance(val, center).mean()
    yield dict(k=1, mean_distance=float(base), reduction=0., ari=None, min_share=1.)
    for k in (2, 4, 8, 16):
        if len(fit) < k:
            continue
        trials = []
        for seed in (SEED, SEED+1):
            model = KMeans(n_clusters=k, random_state=seed, n_init=3).fit(fit)
            centers = model.cluster_centers_
            norms = np.linalg.norm(centers, axis=1, keepdims=True)
            if (norms < 1e-12).any() or len(np.unique(model.labels_)) < k:
                break
            trials.append(nearest(val, centers/norms))
        if len(trials) != 2:
            yield dict(k=k, status="degenerate")
            continue
        (a, d), (b, e) = trials
        mean = float((d.mean()+e.mean())/2)
        yield dict(k=k, mean_distance=mean, reduction=1-mean/base if base else None,
                   ari=float(adjusted_rand_score(a, b)),
                   min_share=min(int(np.bincount(ids, minlength=k).min()) for ids in (a, b))/len(val))


def analyze(train, val, device, rng):
    center = center_of(train)
    if center is None:
        raise ValueError("Undefined normalized class center")
    tr = distance(train, center)
    d = distance(val, center)
    radius = float(np.quantile(d, Q, method="higher"))
    inside = d <= radius
    matched = sample(np.flatnonzero(inside), 4096, rng)
    synthetic = probes(center, d[matched], rng)
    neighbors = kth(train, np.vstack((center, val, synthetic)), device)
    local, probe = neighbors[1:1+len(d)], neighbors[1+len(d):]
    cutoff = float(np.quantile(local, .95, method="higher"))
    sparse = local > cutoff
    var = np.maximum(np.linalg.eigvalsh(np.cov(train, rowvar=False))[::-1], 0)
    share = var/var.sum() if var.sum() else np.zeros_like(var)
    summary = dict(train_n=len(train), val_n=len(val), radius97=radius,
                   center_knn=float(neighbors[0]), center_percentile=float((local < neighbors[0]).mean()),
                   local_p95=cutoff, probes=len(matched),
                   probe_sparse=float((probe > cutoff).mean()), matched_sparse=float(sparse[matched].mean()),
                   inside_sparse_n=int((inside & sparse).sum()), inside_n=int(inside.sum()),
                   outside_dense_n=int((~inside & ~sparse).sum()), outside_n=int((~inside).sum()),
                   pc1=float(share[0]), pc2_total=float(share[:2].sum()),
                   dims90=int(np.searchsorted(share.cumsum(), .9)+1) if share.sum() else None)
    for name, values in (("train", tr), ("validation", d), ("local", local)):
        for p in (5, 25, 50, 75, 95, 96, 97, 98, 99):
            summary[f"{name}_p{p}"] = float(np.quantile(values, p/100, method="higher"))
    arrays = dict(center=center, train_distance=tr, distance=d, local=local,
                  matched_index=matched, probe_local=probe, variance=share)
    return summary, arrays
