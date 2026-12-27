"""Sampled views only. All diagnostic tables use the original features."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from umap import UMAP

from .geometry import SEED, sample

COLORS = ("#126684", "#d46b26", "#298e67", "#a44165", "#7964af", "#987124")


def save(fig, path):
    fig.tight_layout(pad=2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def projection(path, groups, rng):
    # Mark the actual normalized 64-D centers, not centroids of the projected dots.
    limit = 1500 if len(groups) > 1 else 5000
    x = np.vstack([sample(train, limit, rng) for _, train, _, _ in groups])
    samples = [sample(val, limit, rng) for _, _, val, _ in groups]
    points = np.vstack(samples + [np.stack([g[3] for g in groups])])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pca = PCA(n_components=2, svd_solver="full").fit(x)
    left = pca.transform(points)
    right = UMAP(n_neighbors=min(20, len(x)-1), min_dist=.1, random_state=SEED,
                 transform_seed=SEED, n_jobs=1, init="random").fit(x).transform(points)
    for ax, values, title in zip(axes, (left, right),
                                 (f"PCA  |  {pca.explained_variance_ratio_.sum():.1%} variance", "UMAP")):
        start = 0
        for i, ((label, _, _, _), s) in enumerate(zip(groups, samples)):
            xy = values[start:start+len(s)]
            ax.scatter(*xy.T, s=6, color=COLORS[i], alpha=.45, linewidths=0, label=label)
            ax.scatter(*values[-len(groups)+i], marker="X", color=COLORS[i] if len(groups)>1 else "#dc652c",
                       edgecolors="black", s=125, linewidths=1, zorder=5)
            start += len(s)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    if len(groups) > 1:
        axes[0].legend(markerscale=3, fontsize=8)
    fig.suptitle(("All classes" if len(groups)>1 else groups[0][0]) +
                 "   /   validation samples and projected training centers (X)")
    save(fig, path)


def distances(path, label, summary, arrays):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6))
    d = arrays["distance"]
    bins = np.histogram_bin_edges(np.r_[d, arrays["train_distance"]], bins=65)
    for name, v, color in (("Train", arrays["train_distance"], COLORS[0]), ("Validation", d, COLORS[1])):
        ax.hist(v, bins=bins, density=True, histtype="step", color=color, lw=1.8, label=name)
    ax.set_ylabel("Probability density")
    ax.legend()
    h = bx.hexbin(d, arrays["local"], gridsize=60, mincnt=1, bins="log", cmap="viridis")
    fig.colorbar(h, ax=bx, label="Validation rows")
    bx.set_ylabel("Distance to 10th training neighbor")
    bx.axhline(summary["local_p95"], color="#a44165", ls=":", label="Local p95")
    for a in (ax, bx):
        a.set_xlabel("Distance to class center")
        a.axvline(summary["radius97"], color="#303a46", ls="--", label="B1 q97")
        a.legend()
    fig.suptitle(label+"   /   64-D geometry by true class")
    save(fig, path)
