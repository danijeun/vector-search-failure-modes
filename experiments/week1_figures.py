"""Figures for the Week 1 proposal, built from results/week1/*.csv and *.npy."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "week1"

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 4, "savefig.dpi": 300,
})


def pareto(d):
    """Best recall reachable at each speed: keep points no other point beats on both axes."""
    d = d.sort_values("qps", ascending=False)
    keep, best = [], -1.0
    for _, r in d.iterrows():
        if r.recall > best:
            keep.append(r); best = r.recall
    return pd.DataFrame(keep)


def fig_tradeoff():
    h = pd.read_csv(R / "hnsw.csv"); l = pd.read_csv(R / "lsh_tuning.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for q, ls in (("ID", "-"), ("OOD", "--")):
        d = h[h.queries == q].sort_values("ef")
        ax.plot(d.qps, d.recall, ls, marker="o", color=BLUE, label=f"HNSW (ef sweep), {q}")
        d = pareto(l[l.queries == q])
        ax.plot(d.qps, d.recall, ls, marker="s", color=ORANGE, label=f"LSH (best K, L), {q}")
    bq = l.brute_qps.iloc[0]
    ax.plot([bq], [1.0], marker="D", color=INK2, ls="none", label="exact brute force")
    ax.set_xscale("log"); ax.set_xlabel("queries per second (1 thread, log scale)")
    ax.set_ylabel("recall@10"); ax.set_ylim(0, 1.03)
    ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout(); fig.savefig(R / "fig_tradeoff.png"); plt.close(fig)


def fig_trees_and_contrast():
    e = pd.read_csv(R / "exact.csv").dropna(subset=["KDTree_ms"]).sort_values("dims")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.4))
    a.plot(e.dims, e.brute_ms / e.KDTree_ms, marker="o", color=BLUE, label="KD tree")
    a.plot(e.dims, e.brute_ms / e.BallTree_ms, marker="s", color=ORANGE, label="Ball tree")
    a.axhline(1, color=INK2, lw=0.8)
    a.text(2.1, 1.12, "= brute force", ha="left", va="bottom", color=INK2, fontsize=6.5)
    a.set_xscale("log", base=2); a.set_yscale("log")
    a.set_xlabel("dimensions kept (PCA of the 1024 dim vectors)")
    a.set_ylabel("speedup over brute force"); a.legend(fontsize=6.5)
    a.set_title("(a) exact tree indexes vs dimension", fontsize=8, color=INK)

    rid = np.load(R / "diag_ID.npy"); rood = np.load(R / "diag_OOD.npy")
    bins = np.linspace(1.0, 3.0, 41)          # 4% of ID queries are near duplicates (C_r > 3), clipped into the last bin
    b.hist(np.clip(rid[0], 1, 3), bins=bins, color=BLUE, alpha=0.75, label="ID: held out passages")
    b.hist(np.clip(rood[0], 1, 3), bins=bins, color=ORANGE, alpha=0.75, label="OOD: real Bing queries")
    b.set_xlabel("relative contrast (mean distance / NN distance)")
    b.set_ylabel("queries"); b.legend(fontsize=6.5)
    b.set_title("(b) query difficulty", fontsize=8, color=INK)
    fig.tight_layout(); fig.savefig(R / "fig_trees_contrast.png"); plt.close(fig)


if __name__ == "__main__":
    fig_tradeoff(); fig_trees_and_contrast(); print("figures ->", R.relative_to(ROOT))
