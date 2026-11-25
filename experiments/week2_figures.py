"""Figures for Week 2, built only from results/week2/*.csv (rerun any time, no data needed).

Synthetic points show the mean over 3 seeds with a band from the lowest to the highest
seed, so the reader can see whether a change is bigger than seed to seed variation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "week2"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.8, "lines.markersize": 5, "savefig.dpi": 300,
    "axes.titlesize": 8, "axes.titlecolor": INK,
})


def band(ax, df, x, y, color, label, marker="o", ls="-"):
    """Mean over seeds with a min to max band."""
    g = df.groupby(x)[y].agg(["mean", "min", "max"]).reset_index().sort_values(x)
    ax.fill_between(g[x], g["min"], g["max"], color=color, alpha=0.18, lw=0)
    ax.plot(g[x], g["mean"], ls, marker=marker, color=color, label=label)
    return g


def log2x(ax, ticks):
    ax.set_xscale("log", base=2); ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def plain_log_y(ax):
    """Log y axis with plain number labels (30, 100, 300) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def save(fig, name):
    fig.tight_layout(); fig.savefig(R / name); plt.close(fig); print("wrote", name)


def lsh_cost(sweep: pd.DataFrame, keys: list[str], target: float = 0.9) -> pd.DataFrame:
    """Fraction of the data LSH must compare to reach the target recall, interpolated.

    For each K, recall and cost both grow with L; interpolate the cost at the target recall
    between the two L values around it (on a log cost scale), then keep the cheapest K.
    1.0 if no tested setting reaches the target. Smoother than taking the cheapest grid point."""
    import numpy as np
    out = []
    for key, g in sweep.groupby(keys):
        best = 1.0
        for _, h in g.groupby("K"):
            h = h.sort_values("L")
            r, c = h.recall.to_numpy(), h.cand_frac.to_numpy()
            i = np.argmax(r >= target) if (r >= target).any() else None
            if i is None:
                continue
            if i == 0:
                best = min(best, c[0]); continue
            f = (target - r[i - 1]) / max(r[i] - r[i - 1], 1e-12)
            best = min(best, float(np.exp(np.log(max(c[i - 1], 1e-9)) + f * (np.log(c[i]) - np.log(max(c[i - 1], 1e-9))))))
        out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,))) | {"lsh_cost": best})
    return pd.DataFrame(out)


KEYS = {"c1_synthetic": ["exp", "seed", "ambient", "intrinsic", "queries"], "c1_dbpedia": ["dim", "queries"],
        "c2_synthetic": ["seed", "kind", "level", "queries"], "c2_msmarco": ["seed", "queries"]}


def load(name: str) -> pd.DataFrame:
    """Points table with the interpolated LSH cost (column lsh_cost) joined in."""
    p = pd.read_csv(R / f"{name}_points.csv")
    return p.merge(lsh_cost(pd.read_csv(R / f"{name}_lsh.csv"), KEYS[name]), on=KEYS[name], how="left")




# ---------------------------------------------------------------- C1 synthetic
def fig_c1_synthetic():
    p = load("c1_synthetic")
    e1, e2a, e2b = (p[p.exp == e] for e in ("E1", "E2a", "E2b"))
    series = [  # (data, x column, color, marker, label)
        (e1, "ambient", BLUE, "o", "Gaussian: intrinsic = ambient = d"),
        (e2a, "intrinsic", ORANGE, "s", "Manifold: intrinsic = d, ambient 1024"),
        (e2b, "ambient", AQUA, "^", "Manifold: intrinsic 8, ambient = d"),
    ]
    panels = [
        ("hnsw_recall", "HNSW recall@10 at ef = 32", (0, 1.03), "linear"),
        ("hnsw_ef_for_target", "HNSW ef needed for recall 0.9", None, "log"),
        ("lsh_cost", "LSH: fraction of data compared\nfor recall 0.9", (0, 1.03), "linear"),
        ("balltree_speedup", "Ball tree speedup over brute force", None, "log"),
        ("lid_median", "Measured local intrinsic dimension", None, "log"),
        ("rc_median", "Relative contrast (median)", None, "log"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, (col, title, ylim, yscale) in zip(axes.ravel(), panels):
        for df, x, color, mk, lab in series:
            d = df.copy()
            band(ax, d, x, col, color, lab, marker=mk)
        log2x(ax, [4, 16, 64, 256, 1024])
        if yscale == "log":
            plain_log_y(ax)
        if ylim:
            ax.set_ylim(*ylim)
        if col == "balltree_speedup":
            ax.axhline(1, color=INK2, lw=0.8)
        if col == "hnsw_ef_for_target":
            ax.text(256, 40, "Gaussian d >= 128:\nnot reached at ef 512", ha="center",
                    fontsize=6, color=INK2)
        ax.set_title(title); ax.set_xlabel("dimension d")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(R / "fig_c1_synthetic.png"); plt.close(fig); print("wrote fig_c1_synthetic.png")


# ---------------------------------------------------------------- C1 DBpedia
def fig_c1_dbpedia():
    p = load("c1_dbpedia").sort_values("dim")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2))
    ax = axes[0]
    ax.plot(p.dim, p.hnsw_recall, "-o", color=BLUE, label="HNSW, ef = 32")
    ax.plot(p.dim, p.lsh_recall, "-s", color=ORANGE, label="LSH, K = 10, L = 32")
    ax.set_ylim(0, 1.03); ax.set_title("Index recall@10 vs exact at d"); ax.legend(fontsize=6)
    ax = axes[1]
    ax.plot(p.dim, p.hnsw_ef_for_target, "-o", color=BLUE)
    plain_log_y(ax); ax.set_title("HNSW ef needed for recall 0.9")
    ax = axes[2]
    ax.plot(p.dim, p.lsh_cost, "-s", color=ORANGE)
    ax.set_ylim(0, 1.03); ax.set_title("LSH: fraction compared\nfor recall 0.9")
    ax = axes[3]
    ax.plot(p.dim, p.exact_recall_vs_3072, "-D", color=INK2)
    ax.set_ylim(0, 1.03); ax.set_title("Exact search at d: share of\nthe 3072 dim neighbors kept")
    for ax in axes:
        log2x(ax, [64, 256, 1024, 3072]); ax.set_xlabel("dimensions kept")
    save(fig, "fig_c1_dbpedia.png")


# ---------------------------------------------------------------- C2 synthetic
def fig_c2_synthetic():
    p = load("c2_synthetic")
    s0 = p[(p.kind == "shift") & (p.level == 0)].assign(kind="between")   # mix 0 = in distribution
    p = pd.concat([p, s0])
    panels = [
        ("hnsw_recall", "HNSW recall@10, ef = 32", (0, 1.03), "linear"),
        ("hnsw_recall_p5", "HNSW recall, worst 5%\nof queries, ef = 32", (0, 1.03), "linear"),
        ("hnsw_ef_for_target", "HNSW ef needed\nfor recall 0.9", None, "log"),
        ("lsh_cost", "LSH: fraction of data\ncompared for recall 0.9", (0, 1.03), "linear"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharey="col")
    for row, (kind, xl) in enumerate((("shift", "shift s along one direction"),
                                      ("between", "mix between two clusters"))):
        d = p[p.kind == kind].copy()
        for ax, (col, title, ylim, yscale) in zip(axes[row], panels):
            band(ax, d, "level", col, BLUE if kind == "shift" else ORANGE, kind)
            if yscale == "log":
                plain_log_y(ax)
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xlabel(xl)
            if row == 0:
                ax.set_title(title)
    save(fig, "fig_c2_synthetic.png")


# ---------------------------------------------------------------- C2 MS MARCO
def fig_c2_msmarco():
    h = pd.read_csv(R / "c2_msmarco_hnsw.csv"); lsh = pd.read_csv(R / "c2_msmarco_lsh.csv")
    pts = load("c2_msmarco")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for q, color, mk in (("ID", BLUE, "o"), ("OOD", ORANGE, "s")):
        lab = "held out passages (ID)" if q == "ID" else "real Bing queries (OOD)"
        band(axes[0], h[h.queries == q], "ef", "recall", color, lab, marker=mk)
        band(axes[1], h[h.queries == q], "ef", "recall_p5", color, lab, marker=mk)
        # LSH best recall reachable at each budget (fraction of the data compared), per seed then averaged
        best = []
        for seed, g in lsh[lsh.queries == q].groupby("seed"):
            for f in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
                ok = g[g.cand_frac <= f]
                best.append(dict(seed=seed, budget=f, recall=ok.recall.max() if len(ok) else 0.0))
        band(axes[2], pd.DataFrame(best), "budget", "recall", color, lab, marker=mk)
    for ax in axes[:2]:
        log2x(ax, [16, 64, 256]); ax.set_xlabel("ef (search list size)"); ax.set_ylim(0, 1.03)
    axes[0].set_title("HNSW recall@10 (mean)"); axes[1].set_title("HNSW recall@10, worst 5% of queries")
    axes[2].set_xscale("log"); axes[2].set_ylim(0, 1.03)
    axes[2].set_xlabel("fraction of the data compared"); axes[2].set_title("LSH best recall at each cost")
    axes[0].legend(fontsize=6, loc="lower right")
    save(fig, "fig_c2_msmarco.png")
    return pts


# ---------------------------------------------------------------- everything vs LID
def fig_lid_explains():
    """One view across all experiments: does measured LID predict HNSW recall?"""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    groups = []
    f = R / "c1_synthetic_points.csv"
    if f.exists():
        p = load("c1_synthetic"); groups.append((p, BLUE, "o", "synthetic dimension sweeps (C1)"))
    f = R / "c2_synthetic_points.csv"
    if f.exists():
        p = load("c2_synthetic"); groups.append((p, ORANGE, "s", "synthetic query shift (C2)"))
    real = []
    for name in ("c1_dbpedia", "c2_msmarco"):
        if (R / f"{name}_points.csv").exists():
            real.append(load(name))
    if real:
        groups.append((pd.concat(real), AQUA, "D", "real data (DBpedia cuts, MS MARCO ID and OOD)"))
    for df, color, mk, lab in groups:
        axes[0].scatter(df.lid_median, df.hnsw_recall, s=22, color=color, marker=mk, label=lab,
                        edgecolor="white", linewidth=0.6)
        axes[1].scatter(df.lid_median, df.lsh_cost, s=22, color=color,
                        marker=mk, label=lab, edgecolor="white", linewidth=0.6)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("measured local intrinsic dimension (median over queries)")
    axes[0].set_ylabel("HNSW recall@10 at ef = 32"); axes[0].set_ylim(0, 1.03)
    axes[1].set_ylabel("LSH fraction compared for recall 0.9"); axes[1].set_ylim(0, 1.03)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(R / "fig_lid_explains.png"); plt.close(fig); print("wrote fig_lid_explains.png")


if __name__ == "__main__":
    for fn, need in ((fig_c1_synthetic, "c1_synthetic_points.csv"), (fig_c1_dbpedia, "c1_dbpedia_points.csv"),
                     (fig_c2_synthetic, "c2_synthetic_points.csv"), (fig_c2_msmarco, "c2_msmarco_points.csv"),
                     (fig_lid_explains, None)):
        if need is None or (R / need).exists():
            fn()
        else:
            print("skip", fn.__name__, "(no", need + ")")
