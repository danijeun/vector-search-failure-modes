"""Week 4, the two cases Week 3 left open: where does the HNSW search go wrong?

Open 1: synthetic queries shifted by s = 2 miss in every hubness bin.
Open 2: DBpedia at 64 dims: the true neighbors are more hub like than at 3072 dims, yet the
        search spends more distance computations for lower recall.

(a) Entry point test. The Week 3 graph (FAISS, M = 16, efConstruction 200) is searched with
    our own HNSW search (`knnfail.graph`, checked against FAISS) at ef = 32, three ways:
    normal (upper level descent), oracle (level 0 starts at the query's true nearest
    neighbor) and random (level 0 starts at a random node). If the oracle start fixes recall,
    the failure is navigation: the search enters the wrong region. If not, the graph around
    the true neighbors is the problem. Per query we also record the share of evaluated nodes
    that are hubs (top 5% of N_10), how similar the level 0 entry is to the query, and how
    tightly its true neighbors hang together: links among them in the level 0 graph and
    their mean pairwise cosine. A query whose neighbors are far apart and barely linked
    cannot be served by one greedy walk, wherever it starts.

(b) Hubness reduction. Centering (subtract the base mean, renormalize) is a standard way to
    reduce hubness for cosine data (Suzuki et al. 2013; Hara et al. 2015). A graph is built on
    the centered vectors, searched with centered queries, and its top ef candidates are
    reranked with the original cosine. Compared with the original graph under the same
    protocol (recall vs distance computations, the ef reranking reads included)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from knnfail.bench import append_csv, done_keys                   # noqa: E402
from knnfail.data import load_dbpedia, load_msmarco, truncate     # noqa: E402
from knnfail.graph import HNSWGraph                               # noqa: E402
from knnfail.metrics import exact_knn, hubness                    # noqa: E402
from knnfail.runinfo import run_info                              # noqa: E402
from knnfail.synthetic import Clusters                            # noqa: E402
from week3_mechanism import CONFIG as W3, k_occurrence            # noqa: E402

CONFIG = dict(seed=0, k=10, M=16, efc=200, ef=32, hub_top=0.05, hub_points=5_000,
              ef_sweep=[10, 16, 32, 64, 128, 256], threads=16,
              msmarco=W3["msmarco"], synthetic=W3["synthetic"],
              dbpedia=dict(W3["dbpedia"], queries=1_000))
OUT = ROOT / "results" / "week4"
QCSV, SCSV, CCSV = OUT / "a_paths_queries.csv", OUT / "a_paths_sets.csv", OUT / "b_centering.csv"


def build(X):
    faiss.omp_set_num_threads(CONFIG["threads"])
    idx = faiss.IndexHNSWFlat(X.shape[1], CONFIG["M"], faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = CONFIG["efc"]
    t = time.perf_counter(); idx.add(X)
    return idx, time.perf_counter() - t


def sample_skew(X, seed):
    rng = np.random.default_rng(seed)
    hp = rng.choice(len(X), min(CONFIG["hub_points"], len(X)), replace=False)
    ids, _ = exact_knn(X, X[hp], CONFIG["k"] + 1)
    ids = np.array([r[r != i][:CONFIG["k"]] for r, i in zip(ids, hp)])
    return hubness(ids, len(X))["skew"]


def entry_test(data, base, queries, log):
    C, k = CONFIG, CONFIG["k"]
    nk = k_occurrence(base, k)
    hub = nk >= np.quantile(nk, 1 - C["hub_top"])
    idx, _ = build(base)
    G = HNSWGraph(idx, base)
    rng = np.random.default_rng([C["seed"], 9])
    rows, sets = [], []
    for name, Q in queries.items():
        gt, gs = exact_knn(base, Q, k)
        links, spread = [], []
        for g in gt:
            L0 = G.links[0][g]
            links.append(int(np.isin(L0, g).sum()))              # directed links among the 10
            P = base[g] @ base[g].T
            spread.append(float((P.sum() - k) / (k * k - k)))
        starts = {"normal": [None] * len(Q), "oracle": gt[:, 0].tolist(),
                  "random": rng.integers(0, len(base), len(Q)).tolist()}
        for mode, st in starts.items():
            rec, nd, hs, es, eh = [], [], [], [], []
            for j, q in enumerate(Q):
                top, n_d, ev, e0 = G.search(q, k, C["ef"], entry=st[j])
                r = len(set(top.tolist()) & set(gt[j].tolist())) / k
                rec.append(r); nd.append(n_d); hs.append(hub[ev].mean())
                es.append(float(base[e0] @ q)); eh.append(float(gs[j, 0]))
                rows.append(dict(data=data, queries=name, mode=mode, q=j, recall=r, ndis=n_d,
                                 hub_share=float(hub[ev].mean()), entry_sim=es[-1], nn_sim=eh[-1],
                                 nk_true_mean=float(nk[gt[j]].mean()), links_among_true=links[j],
                                 true_pair_cos=spread[j]))
            sets.append(dict(data=data, queries=name, mode=mode, n=len(base), dim=base.shape[1],
                             recall=float(np.mean(rec)), recall_p5=float(np.percentile(rec, 5)),
                             ndis=float(np.mean(nd)), hub_share=float(np.mean(hs)),
                             entry_sim=float(np.median(es)), nn_sim=float(np.median(eh)),
                             links_among_true=float(np.mean(links)), true_pair_cos=float(np.mean(spread))))
            s = sets[-1]
            log(f"    {name:12s} {mode:6s}: recall {s['recall']:.3f} p5 {s['recall_p5']:.2f} "
                f"ndis {s['ndis']:.0f} hub share {s['hub_share']:.3f} (base {C['hub_top']:.2f}) "
                f"entry sim {s['entry_sim']:.3f} vs nn {s['nn_sim']:.3f} "
                f"links among true {s['links_among_true']:.1f} pair cos {s['true_pair_cos']:.3f}")
    del G, idx
    append_csv(QCSV, rows)
    append_csv(SCSV, sets)


def centering_test(data, base, queries, log):
    C, k = CONFIG, CONFIG["k"]
    mu = base.mean(0)
    cen = lambda X: np.ascontiguousarray((X - mu) / np.linalg.norm(X - mu, axis=1, keepdims=True))
    rows = []
    for variant in ("original", "centered"):
        B = base if variant == "original" else cen(base)
        skew = sample_skew(B, C["seed"])
        idx, bs = build(B)
        faiss.omp_set_num_threads(1)
        st = faiss.cvar.hnsw_stats
        for name, Q in queries.items():
            gt, _ = exact_knn(base, Q, k)
            Qv = Q if variant == "original" else cen(Q)
            for ef in C["ef_sweep"]:
                p = faiss.SearchParametersHNSW(efSearch=ef)
                st.reset()
                t = time.perf_counter()
                _, I = idx.search(Qv, ef, params=p)
                found = []
                for q, cand in zip(Q, I):                       # rerank with the original cosine
                    cand = cand[cand >= 0]
                    found.append(cand[np.argsort(-(base[cand] @ q))[:k]])
                el = time.perf_counter() - t
                r = np.array([len(set(f.tolist()) & set(g.tolist())) / k for f, g in zip(found, gt)])
                rows.append(dict(data=data, queries=name, variant=variant, ef=ef, skew=skew, build_s=bs,
                                 recall=float(r.mean()), recall_p5=float(np.percentile(r, 5)),
                                 ndis=st.ndis / len(Q) + ef, qps=len(Q) / el))
            r32 = [x for x in rows if x["queries"] == name and x["variant"] == variant and x["ef"] == 32][0]
            log(f"    {name:12s} {variant:8s}: skew {skew:.2f} recall@ef32 {r32['recall']:.3f} "
                f"ndis {r32['ndis']:.0f}")
        del idx, B
    append_csv(CCSV, rows)


def run(data, base, queries, done):
    if data not in done["a"]:
        print(time.strftime('%H:%M:%S'), data, "entry test", flush=True)
        entry_test(data, base, queries, print)
    if data not in done["b"]:
        print(time.strftime('%H:%M:%S'), data, "centering", flush=True)
        centering_test(data, base, queries, print)


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a_paths_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = {"a": {x[0] for x in done_keys(SCSV, ["data"])}, "b": {x[0] for x in done_keys(CCSV, ["data"])}}
    seed = C["seed"]
    S = C["synthetic"]                                        # same data as Week 2 E4 / Week 3
    rng = np.random.default_rng([seed, 2])
    M = Clusters(S["clusters"], S["dim"], S["sigma"], rng)
    base = M.sample(S["n_base"], rng)
    u = rng.standard_normal(S["dim"]).astype(np.float32); u /= np.linalg.norm(u)
    q = {f"shift_{s}": M.shifted(S["n_queries"], s, u, rng) for s in S["shifts"]}
    q |= {f"between_{x}": M.between(S["n_queries"], x, rng) for x in S["mixes"]}
    run("synthetic", base, q, done)
    del base, q
    S = C["dbpedia"]
    base, Q = load_dbpedia(S["n_base"], S["n_queries"], seed=seed, n_files=S["n_files"])
    for d in S["dims"]:
        Bd = base if d == base.shape[1] else truncate(base, d)
        run(f"dbpedia_{d}", Bd, {"ID": truncate(Q, d)}, done)
        del Bd
    del base, Q
    D = load_msmarco(C["msmarco"]["n_base"], C["msmarco"]["n_queries"], seed=seed)
    run("msmarco", D.base, {"ID": D.q_id, "OOD": D.q_ood}, done)
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
