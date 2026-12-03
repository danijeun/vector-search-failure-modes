"""Figures for Week 3, built only from results/week2 and results/week3 CSVs (no data needed).

fig_why.png          why the failures happen: LSH exponent rho vs measured cost (all 118 Week 2
                     settings); HNSW per query recall vs graph in-degree of the true neighbors
fig_mitigations.png  original vs improved for each mitigation, with its cost
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import week2_figures as w2                                    # noqa: E402
from week2_figures import AQUA, BLUE, INK2, ORANGE, plt       # noqa: E402

R2, R3 = ROOT / "results" / "week2", ROOT / "results" / "week3"
PURPLE, GREY = "#7b4fc9", "#8a8985"
EXP = {"E1": ("Gaussian (C1)", BLUE, "o"), "E2a": ("Manifold, intrinsic varies", ORANGE, "s"),
       "E2b": ("Manifold, intrinsic 8", AQUA, "^"), "E3": ("DBpedia truncation", PURPLE, "D"),
       "E4": ("Clusters, query shift", GREY, "v"), "E5": ("MS MARCO ID / OOD", "#c43d3d", "P")}


def save(fig, name):
    fig.tight_layout(); fig.savefig(R3 / name); plt.close(fig); print("wrote", name)


def week2_costs() -> pd.DataFrame:
    """Every Week 2 setting with its interpolated LSH cost for recall 0.9, keyed like a1_lsh_rho."""
    out = []
    p = w2.load("c1_synthetic")
    p["setting"] = [f"ambient={a},intrinsic={i}" for a, i in zip(p.ambient, p.intrinsic)]
    out.append(p)
    p = w2.load("c2_synthetic")
    p["setting"] = "clusters"
    out.append(p)
    p = w2.load("c1_dbpedia"); p["setting"] = [f"dim={d}" for d in p.dim]; out.append(p)
    p = w2.load("c2_msmarco"); p["setting"] = "msmarco"; out.append(p)
    cols = ["exp", "seed", "setting", "queries", "lsh_cost", "hnsw_ef_for_target"]
    return pd.concat([x[cols] for x in out], ignore_index=True)


def panel_rho(ax):
    rho = pd.read_csv(R3 / "a1_lsh_rho.csv")
    rho = rho[rho.queries != "done"]
    rho["seed"] = rho.seed.astype(int)
    m = rho.merge(week2_costs(), on=["exp", "seed", "setting", "queries"], how="inner")
    assert len(m) == len(rho), (len(m), len(rho))
    from scipy.stats import spearmanr
    s = spearmanr(m.rho_median, m.lsh_cost).statistic
    for e, (lab, c, mk) in EXP.items():
        g = m[m.exp == e]
        ax.scatter(g.rho_median, g.lsh_cost, s=14, color=c, marker=mk, label=lab, alpha=0.85, lw=0)
    fit = m[(m.rho_median > 0.4) & (m.lsh_cost < 1)]
    b, a = np.polyfit(fit.rho_median, np.log(fit.lsh_cost), 1)
    x = np.linspace(0.4, 1, 50)
    ax.plot(x, np.exp(a + b * x), "--", color=INK2, lw=1,
            label=f"fit for rho > 0.4: cost ~ e^({b:.1f} rho)\n(theory n^rho: e^({np.log(1e5):.1f} rho))")
    m.attrs["slope"] = b
    ax.set_yscale("log"); ax.set_ylim(5e-3, 1.3); ax.set_xlim(0, 1)
    ax.set_xlabel("LSH exponent rho (median over queries)")
    ax.set_ylabel("Fraction of data compared for recall 0.9")
    ax.set_title(f"(a) LSH cost vs rho, {len(m)} Week 2 settings (Spearman {s:.2f})")
    ax.legend(fontsize=6, loc="lower right", handletextpad=0.2)
    return m


def panel_nk(ax):
    """Recall per bin of N_k of the true neighbors. Bins are shared by all query sets of one
    dataset, so ID and OOD queries are compared at the same neighbor hubness."""
    q = pd.read_csv(R3 / "a2_mechanism_queries.csv")
    sets = [("msmarco", "ID", "MS MARCO passages (ID)", BLUE, "o-"),
            ("msmarco", "OOD", "MS MARCO questions (OOD)", ORANGE, "o-")]
    for data in ("msmarco",):
        d = q[q.data == data]
        edges = np.unique(np.quantile(d.nk_true_mean, np.linspace(0, 1, 6)))
        for dd, name, lab, c, st in sets:
            if dd != data:
                continue
            g = d[d.queries == name].copy()
            g["bin"] = pd.cut(g.nk_true_mean, edges, include_lowest=True)
            b = g.groupby("bin", observed=True).agg(x=("nk_true_mean", "median"), y=("recall", "mean"))
            low = (g.nk_true_mean <= edges[1]).mean()
            ax.plot(b.x, b.y, st, color=c, label=f"{lab}: {low:.0%} in lowest bin", ms=4)
    ax.set_xlabel("N_10 of the true neighbors (bin median)")
    ax.set_ylabel("HNSW recall@10 at ef 32")
    ax.set_title("(b) MS MARCO: misses concentrate on anti-hub neighbors")
    ax.legend(fontsize=6)


def fig_why():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    panel_rho(axes[0])
    if (R3 / "a2_mechanism_queries.csv").exists():
        panel_nk(axes[1])
    save(fig, "fig_why.png")


def panel_m1(ax):
    d = pd.read_csv(R3 / "m1_pca_exact.csv")
    cases = [("dbpedia", "ID", 128, "DBpedia 3072 to 128", PURPLE),
             ("msmarco", "ID", 128, "MS MARCO ID 1024 to 128", BLUE),
             ("msmarco", "OOD", 128, "MS MARCO OOD 1024 to 128", ORANGE),
             ("gaussian", "ID", 64, "Gaussian 256 to 64", GREY)]
    for data, q, r, lab, color in cases:
        for method, ls, mk in [("pca", "-", "o"), ("truncate", ":", None)]:
            g = d[(d.data == data) & (d.queries == q) & (d.r == r) & (d.method == method)].sort_values("C")
            ax.plot(g.C, g.recall, ls, marker=mk, ms=3.5, color=color,
                    label=lab if method == "pca" else None)
    ax.plot([], [], ":", color=INK2, label="dotted: truncation instead of PCA")
    w2.log2x(ax, [10, 20, 50, 100, 200, 500])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Candidates reranked with full vectors (C)")
    ax.set_ylabel("Recall@10 vs full dimension neighbors")
    ax.set_title("(a) M1: exact search in r dims + rerank")
    ax.legend(fontsize=5.5, loc="lower right", bbox_to_anchor=(1, 0.2))


def panel_m1_hnsw(ax):
    d = pd.read_csv(R3 / "m1_pca_hnsw.csv")
    styles = [("full", 10, GREY, "o", "HNSW on all 3072 dims"),
              ("pca256+rerank", 50, PURPLE, "s", "PCA 256 + rerank 50"),
              ("pca256+rerank", 100, PURPLE, "D", "PCA 256 + rerank 100"),
              ("truncate256+rerank", 50, AQUA, "^", "truncate 256 + rerank 50"),
              ("truncate256", 10, AQUA, "v", "truncate 256, no rerank")]
    for v, C, c, mk, lab in styles:
        g = d[(d.variant == v) & (d.C == C)].sort_values("ef")
        ax.plot(g.qps, g.recall, marker=mk, ms=3.5, color=c, label=lab,
                ls="--" if v == "truncate256" else "-")
    ax.set_xscale("log")
    ax.set_xlabel("Queries per second, one thread (rerank included)")
    ax.set_ylabel("Recall@10 vs 3072 dim neighbors")
    ax.set_title("(b) M1 with HNSW, DBpedia")
    ax.legend(fontsize=5.5)


def panel_m2(ax):
    d = pd.read_csv(R3 / "m2_multiprobe.csv")
    rows = []
    for (seed, q, T), g in d.groupby(["seed", "queries", "T"]):
        best = None
        for K, h in g.groupby("K"):
            h = h.sort_values("L")
            ok = h[h.recall >= 0.9]
            if len(ok):
                cand = (int(ok.L.iloc[0]), float(ok.cand_frac.iloc[0]))
                if best is None or cand < best:
                    best = cand
        if best:
            rows.append(dict(seed=seed, queries=q, T=T, L=best[0], frac=best[1]))
    b = pd.DataFrame(rows)
    for q, c in [("ID", BLUE), ("OOD", ORANGE)]:
        w2.band(ax, b[b.queries == q], "T", "L", c, f"{q}: tables needed")
    w2.log2x(ax, sorted(b["T"].unique()))
    ax.set_yscale("log", base=2); ax.set_yticks([4, 8, 16, 32, 64]); ax.set_yticklabels(["4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set_xlabel("Buckets probed per table (T)")
    ax.set_ylabel("Fewest tables reaching recall 0.9")
    ax.set_title("(b) M2: multiprobe LSH")
    ax.legend(fontsize=6)
    return b


def panel_m3(ax):
    d = pd.read_csv(R3 / "m3_hnsw.csv")
    d = d[d.data == "msmarco"]
    styles = {"M16": (GREY, "o", "M 16 (Week 2)"), "M32": (BLUE, "s", "M 32"), "M48": (PURPLE, "D", "M 48"),
              "M16+q5980": (ORANGE, "^", "M 16 + 5,980 past queries"),
              "M16+p5980": (AQUA, "v", "M 16 + 5,980 extra passages")}
    for v, (c, mk, lab) in styles.items():
        g = d[(d.variant == v) & (d.queries == "OOD")].groupby("ef")[["recall", "qps"]].mean()
        if len(g):
            ax.plot(g.qps, g.recall, marker=mk, color=c, label=lab, ms=3.5)
    ax.set_xscale("log")
    ax.set_xlabel("Queries per second, one thread")
    ax.set_ylabel("Recall@10, OOD questions")
    ax.set_title("(c) M3: HNSW, MS MARCO OOD")
    ax.legend(fontsize=6)


def fig_mitigations():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    panel_m1(axes[0, 0]); panel_m1_hnsw(axes[0, 1])
    panel_m2(axes[1, 0]); panel_m3(axes[1, 1])
    axes[1, 0].set_title("(c) M2: multiprobe LSH, MS MARCO")
    axes[1, 1].set_title("(d) M3: HNSW, MS MARCO OOD questions")
    save(fig, "fig_mitigations.png")


if __name__ == "__main__":
    fig_why()
    fig_mitigations()
