"""Figures for Week 4, built only from results/week4 CSVs (no data needed).

fig_size.png      C3: HNSW ef for recall 0.9, LSH cost for recall 0.9 (with the n^(rho - 1)
                  rate from theory) and throughput, as the MS MARCO base grows 16x
fig_paths.png     where HNSW goes wrong: normal vs oracle vs random start; recall vs links
                  among the true neighbors; hubness reduction by centering (DBpedia)
fig_m3_combined.png  M = 32 + query bridges vs each alone, recall vs queries per second
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import week2_figures as w2                                    # noqa: E402
from week2_figures import AQUA, BLUE, ORANGE, band, plt # noqa: E402

R4 = ROOT / "results" / "week4"
PURPLE, GREY, RED = "#7b4fc9", "#8a8985", "#c43d3d"
QC = {"ID": (BLUE, "o", "Held out passages (ID)"), "OOD": (ORANGE, "s", "User questions (OOD)")}


def save(fig, name):
    fig.tight_layout(); fig.savefig(R4 / name); plt.close(fig); print("wrote", name)


def sizes_x(ax, ns):
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([f"{n // 1000:g}k" if n % 1000 == 0 else f"{n / 1000:g}k" for n in ns])
    ax.minorticks_off(); ax.set_xlabel("Base size n (MS MARCO passages)")


def fig_size():
    P = pd.read_csv(R4 / "c3_size_points.csv")
    L = w2.lsh_cost(pd.read_csv(R4 / "c3_size_lsh.csv"), ["seed", "n", "queries"])
    m = P.merge(L, on=["seed", "n", "queries"])
    ns = sorted(m.n.unique())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axes[0]
    for q, (c, mk, lab) in QC.items():
        band(ax, m[m.queries == q], "n", "hnsw_ef_for_target", c, lab, marker=mk)
    ax.set_ylabel("HNSW ef needed for recall 0.9"); ax.set_ylim(0, 40); sizes_x(ax, ns)
    ax.set_title("(a) HNSW: the OOD gap grows with n"); ax.legend(loc="lower right")
    ax = axes[1]
    for q, (c, mk, lab) in QC.items():
        g = band(ax, m[m.queries == q], "n", "lsh_cost", c, lab, marker=mk)
        rho = m[m.queries == q].groupby("n").lsh_rho_median.mean().reindex(g.n).values
        th = g.n.values ** (rho - 1)
        ax.plot(g.n, th * g["mean"].iloc[0] / th[0], "--", color=c, lw=1)
    ax.set_ylabel("LSH: fraction compared for recall 0.9"); ax.set_ylim(0, 0.6); sizes_x(ax, ns)
    ax.set_title("(b) LSH vs theory n^(rho-1) (dashed)")
    ax = axes[2]
    g = m[m.queries == "ID"].groupby("n").brute_qps.mean()
    ax.plot(g.index, g.values, "-^", color=GREY, label="Brute force")
    for q, (c, mk, lab) in QC.items():
        x = m[m.queries == q].copy()
        x["qps90"] = x.hnsw_speedup_at_target * x.brute_qps
        g = x.groupby("n").qps90.mean()
        ax.plot(g.index, g.values, "-" + mk, color=c, label=f"HNSW at recall 0.9, {q}")
    ax.set_yscale("log"); ax.set_ylabel("Queries per second (1 thread)"); sizes_x(ax, ns)
    ax.set_title("(c) Throughput"); ax.legend(loc="center left", fontsize=6.5)
    save(fig, "fig_size.png")


def fig_paths():
    S = pd.read_csv(R4 / "a_paths_sets.csv")
    Q = pd.read_csv(R4 / "a_paths_queries.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    order = [("synthetic", "shift_0.0", "Syn. s=0"), ("synthetic", "shift_2.0", "Syn. s=2"),
             ("synthetic", "between_0.5", "Syn. between"), ("msmarco", "ID", "MARCO ID"),
             ("msmarco", "OOD", "MARCO OOD"), ("dbpedia_3072", "ID", "DBp 3072"), ("dbpedia_64", "ID", "DBp 64")]
    modes = [("normal", BLUE, "Normal start"), ("oracle", AQUA, "Start at true NN"), ("random", GREY, "Random start")]
    x = np.arange(len(order)); w = 0.27
    for i, (mode, c, lab) in enumerate(modes):
        v = [S[(S.data == d) & (S.queries == q) & (S["mode"] == mode)].recall.iloc[0] for d, q, _ in order]
        ax.bar(x + (i - 1) * w, v, w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([o[2] for o in order], rotation=35, ha="right", fontsize=6.5)
    ax.set_ylim(0.5, 1.08); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("HNSW recall@10 at ef 32"); ax.legend(fontsize=6, loc="upper center", ncol=3, handlelength=1, columnspacing=0.8)
    ax.set_title("(a) A better start barely helps")
    ax = axes[1]
    n = Q[Q["mode"] == "normal"].copy()
    bins = [-1, 2, 5, 10, 20, 90]
    labs = ["0-2", "3-5", "6-10", "11-20", ">20"]
    n["lb"] = pd.cut(n.links_among_true, bins, labels=labs)
    for (d, q, lab), c in zip([order[1], order[4], order[6], order[5]], [GREY, ORANGE, PURPLE, BLUE]):
        g = n[(n.data == d) & (n.queries == q)].groupby("lb", observed=True).recall.agg(["mean", "size"])
        g = g[g["size"] >= 20]
        ax.plot([labs.index(i) for i in g.index], g["mean"], "-o", color=c, label=lab, ms=3.5)
    from scipy.stats import spearmanr
    r = spearmanr(n.links_among_true, n.recall).statistic
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
    ax.set_xlabel("Links among the 10 true neighbors"); ax.set_ylabel("Mean recall@10")
    ax.set_title(f"(b) Poorly linked neighbors are missed\n(Spearman {r:.2f}, all queries)"); ax.legend(fontsize=6.5)
    ax = axes[2]
    C = pd.read_csv(R4 / "b_centering.csv")
    for d, c, lab in [("dbpedia_64", PURPLE, "DBpedia 64"), ("dbpedia_3072", BLUE, "DBpedia 3072")]:
        for v, ls in [("original", "-"), ("centered", "--")]:
            g = C[(C.data == d) & (C.variant == v)].sort_values("ef")
            ax.plot(g.ndis, g.recall, ls, marker="o", ms=3, color=c,
                    label=f"{lab}, {v} (skew {g['skew'].iloc[0]:.2f})")
    ax.set_xscale("log"); ax.set_xlabel("Distance computations per query"); ax.set_ylabel("Recall@10")
    ax.set_title("(c) Less hubness, same recall"); ax.legend(fontsize=6)
    save(fig, "fig_paths.png")


def fig_m3_combined():
    d = pd.read_csv(R4 / "m3_combined.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    st = {"M16": (GREY, "o", "M 16 (original)"), "M16+q5980": (AQUA, "s", "M 16 + bridges"),
          "M32": (BLUE, "^", "M 32"), "M32+q5980": (RED, "D", "M 32 + bridges")}
    for ax, q in zip(axes, ["OOD", "ID"]):
        for v, (c, mk, lab) in st.items():
            g = d[(d.variant == v) & (d.queries == q)].groupby("ef")[["recall", "qps"]].mean()
            ax.plot(g.qps, g.recall, marker=mk, color=c, label=lab, ms=3.5)
        ax.set_xscale("log"); ax.set_xlabel("Queries per second (1 thread)"); ax.set_ylabel("Recall@10")
        ax.set_ylim(0.75, 1.0)
        ax.set_title(f"MS MARCO {'user questions (OOD)' if q == 'OOD' else 'held out passages (ID)'}, 3 seeds")
    axes[0].legend(fontsize=6.5, loc="lower left")
    save(fig, "fig_m3_combined.png")


if __name__ == "__main__":
    fig_size()
    fig_paths()
    fig_m3_combined()
