# Self-contained demo: a simulated 6x8 TMA with missing, split, touching and deformed cores plus debris.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score

from dearray import dearray, buffer_radius


def simulate_tma(n_rows=6, n_cols=8, spacing=1000.0, radius=260.0, cell_spacing=18.0, seed=7):
    rng = np.random.default_rng(seed)
    missing = {(1, 2), (3, 6), (4, 0), (5, 5)}
    touching = {(2, 3): 1, (2, 4): -1}  # two oversized cores that drifted into each other
    slit_cores = {(0, 4), (4, 4)}  # a tissue tear splits these cores in two
    xy, core = [], []
    k = 0
    for i in range(n_rows):
        for j in range(n_cols):
            if (i, j) in missing:
                k += 1
                continue
            cx, cy = j * spacing, i * spacing
            rad = radius * rng.uniform(0.7, 1.15)
            if (i, j) in touching:
                rad = 1.25 * radius
                cx += touching[(i, j)] * (spacing / 2 - rad * 1.1)
            a, b = rad * rng.uniform(0.85, 1.15), rad * rng.uniform(0.85, 1.15)
            step = cell_spacing * rng.uniform(0.85, 1.25)  # cells pack on a jittered hexagonal lattice
            gx, gy = np.meshgrid(np.arange(-a, a, step), np.arange(-b, b, step * 0.866))
            gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * step / 2
            pts = np.c_[gx.ravel(), gy.ravel()] + rng.normal(0, 0.18 * step, (gx.size, 2))
            pts = pts[(pts[:, 0] / a) ** 2 + (pts[:, 1] / b) ** 2 <= 1]
            pts = pts[rng.uniform(size=len(pts)) > 0.08] + [cx, cy]  # a few cells lost in segmentation
            if (i, j) in slit_cores:
                pts = pts[np.abs(pts[:, 0] - cx - rng.uniform(-60, 60)) > 45]
            xy.append(pts)
            core.append(np.full(len(pts), k))
            k += 1
    xy, core = np.vstack(xy), np.concatenate(core)
    n_debris = int(0.02 * len(xy))
    lo, hi = xy.min(axis=0) - 300, xy.max(axis=0) + 300
    xy = np.vstack([xy, rng.uniform(lo, hi, (n_debris, 2))])
    core = np.concatenate([core, np.full(n_debris, -1)])
    theta = np.deg2rad(3.0)  # slide placed slightly askew, plus a mild shear
    A = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ np.array([[1, 0.02], [0, 1]])
    return xy @ A.T, core, n_rows, n_cols


def score(true, pred):
    m = true >= 0  # ARI on real tissue cells; a debris call counts as its own group
    n_true = len(np.unique(true[m]))
    n_pred = len(np.unique(pred[pred >= 0]))  # every reported cluster counts, debris specks included
    return adjusted_rand_score(true[m], pred[m]), n_pred / n_true


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    xy, true, n_rows, n_cols = simulate_tma()
    final, names, stages = dearray(xy, n_rows, n_cols)
    r = stages["radius"]

    methods = {
        "DBSCAN alone": DBSCAN(eps=2 * r, min_samples=5).fit_predict(xy),
        "HDBSCAN alone": HDBSCAN(min_cluster_size=25, copy=True).fit_predict(xy),
        "1. connectivity": stages["regions"],
        "2. + density filter": stages["dense"],
        "3. + grid refinement": final,
    }
    rows = []
    for name, pred in methods.items():
        ari, rc = score(true, pred)
        rows.append({"method": name, "ARI": round(ari, 3), "cluster_ratio": round(rc, 2),
                     "debris_called_debris_pct": round(100 * (pred[true < 0] < 0).mean(), 1)})
    table = pd.DataFrame(rows)
    table.to_csv("results/summary.csv", index=False)
    found = sorted(set(names[final[final >= 0]]))
    pd.DataFrame({"cell_x": xy[:, 0].round(1), "cell_y": xy[:, 1].round(1),
                  "core": np.where(final >= 0, names[np.maximum(final, 0)], "debris")}).to_csv(
        "results/cell_assignments.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    cmap = plt.get_cmap("tab20")
    for ax, labels, title in [(axes[0], stages["regions"], f"Connectivity alone: {score(true, stages['regions'])[1]:.1f} clusters per real core"),
                              (axes[1], final, f"STiLE-style result: {len(found)} cores named on the grid")]:
        deb = labels < 0
        ax.scatter(xy[deb, 0], xy[deb, 1], s=1, color="#bbbbbb")
        ax.scatter(xy[~deb, 0], xy[~deb, 1], s=1, c=cmap(labels[~deb] % 20))
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x (um)")
    axes[0].set_ylabel("y (um)")
    for g in np.unique(final[final >= 0]):
        c = xy[final == g].mean(axis=0)
        axes[1].text(c[0], c[1], names[g], ha="center", va="center", fontsize=7, weight="bold")
    y = np.arange(len(table))
    axes[2].barh(y, table["ARI"], color="#4c72b0")
    for yi, (ari, rc) in enumerate(zip(table["ARI"], table["cluster_ratio"])):
        axes[2].text(ari + 0.01, yi, f"ARI {ari:.2f} | {rc:.2f} clusters/core", va="center", fontsize=8)
    axes[2].set_yticks(y, table["method"])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1.45)
    axes[2].set_xlabel("adjusted Rand index vs true cores")
    axes[2].set_title("Each stage removes a failure mode")
    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=110)
    print(f"buffer radius {r:.1f} um, estimated rotation {stages['angle']:.2f} deg")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
