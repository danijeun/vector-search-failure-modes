"""Week 3, why HNSW fails: per query evidence from inside the graph.

hnswlib does not expose its graph, so this script builds the same HNSW (M = 16,
efConstruction = 200, inner product) with FAISS, which lets us read the level 0 links and
count the distance computations of every search. Per query we record:

* recall@10 at ef 32 and the smallest ef in the sweep that reaches recall 0.9 (1024 = never)
* distance computations and hops of the search at ef 32
* graph in-degree of the query's true 10 neighbors (how many links point at them)
* k-occurrence N_10 of the true neighbors (how often they are in other base points' exact
  10 nearest neighbor lists; low values are anti-hubs, Radovanovic et al. 2010)
* LID and relative contrast of the query

Hypothesis: hard queries are the ones whose true neighbors are anti-hubs with few incoming
links, so a greedy walk rarely arrives at them; their search spends more distance
computations and still ends in the wrong place."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys                   # noqa: E402
from knnfail.data import load_dbpedia, load_msmarco, truncate     # noqa: E402
from knnfail.metrics import exact_knn, lid_mle, relative_contrast # noqa: E402
from knnfail.runinfo import run_info                              # noqa: E402
from knnfail.synthetic import Clusters                            # noqa: E402

CONFIG = dict(seed=0, k=10, lid_k=20, M=16, efc=200, ef=[10, 16, 32, 64, 128, 256, 512], fixed_ef=32,
              msmarco=dict(n_base=200_000, n_queries=1_000),
              synthetic=dict(n_base=100_000, n_queries=500, clusters=100, dim=128, sigma=1.0,
                             shifts=[0.0, 1.0, 2.0], mixes=[0.5]),
              dbpedia=dict(n_base=100_000, n_queries=1_000, n_files=7, dims=[64, 256, 3072]),
              threads=16)
OUT = ROOT / "results" / "week3"
QCSV, SCSV = OUT / "a2_mechanism_queries.csv", OUT / "a2_mechanism_sets.csv"


def k_occurrence(base, k, chunk=5_000):
    """N_k of every base point from the exact k nearest neighbors of every base point
    (chunked NumPy, so no second copy of the base is made)."""
    nk = np.zeros(len(base), dtype=np.int64)
    for s in range(0, len(base), chunk):
        ids, _ = exact_knn(base, base[s:s + chunk], k + 1)
        own = np.arange(s, s + len(ids))[:, None]
        keep = np.array([r[r != i][:k] for r, i in zip(ids, own[:, 0])])
        nk += np.bincount(keep.ravel(), minlength=len(base))
    return nk


def level0_indegree(index):
    h = index.hnsw
    off = faiss.vector_to_array(h.offsets).astype(np.int64)
    nb = faiss.vector_to_array(h.neighbors)
    w = h.cum_nb_neighbors(1) - h.cum_nb_neighbors(0)
    L0 = nb[off[:-1, None] + h.cum_nb_neighbors(0) + np.arange(w)]
    return np.bincount(L0[L0 >= 0], minlength=index.ntotal), (L0 >= 0).sum(1)


def analyse(data, base, queries, log=print):
    C, k = CONFIG, CONFIG["k"]
    t = time.perf_counter()
    nk = k_occurrence(base, k)
    index = faiss.IndexHNSWFlat(base.shape[1], C["M"], faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = C["efc"]
    index.add(base)
    indeg, outdeg = level0_indegree(index)
    log(f"  {data}: N_k + graph in {time.perf_counter() - t:.0f}s")
    faiss.omp_set_num_threads(1)
    st = faiss.cvar.hnsw_stats
    rows, sets = [], []
    for name, Q in queries.items():
        ids, sims = exact_knn(base, Q, C["lid_k"])
        gt = ids[:, :k]
        lid = lid_mle(sims)
        rc = relative_contrast(base, Q, sims[:, 0], seed=C["seed"])
        rec = {}
        for ef in C["ef"]:
            _, I = index.search(Q, k, params=faiss.SearchParametersHNSW(efSearch=ef))
            rec[ef] = np.array([len(set(a) & set(b)) / k for a, b in zip(I, gt)])
        need = np.full(len(Q), 1024.0)
        for ef in reversed(C["ef"]):
            need[rec[ef] >= 0.9] = ef
        p = faiss.SearchParametersHNSW(efSearch=C["fixed_ef"])
        ndis, nhops = np.zeros(len(Q)), np.zeros(len(Q))
        for j in range(len(Q)):
            st.reset(); index.search(Q[j:j + 1], k, params=p)
            ndis[j], nhops[j] = st.ndis, st.nhops
        for j in range(len(Q)):
            rows.append(dict(data=data, queries=name, q=j, recall=rec[C["fixed_ef"]][j], ef_needed=need[j],
                             ndis=ndis[j], nhops=nhops[j],
                             indeg_true_mean=float(indeg[gt[j]].mean()), indeg_true_min=int(indeg[gt[j]].min()),
                             nk_true_mean=float(nk[gt[j]].mean()), nk_true_zero=float((nk[gt[j]] == 0).mean()),
                             lid=float(lid[j]), rc=float(rc[j]), nn_sim=float(sims[j, 0])))
        sets.append(dict(data=data, queries=name, n=len(base), dim=base.shape[1],
                         recall=float(rec[C["fixed_ef"]].mean()), ndis=float(ndis.mean()),
                         indeg_true=float(indeg[gt].mean()), indeg_base=float(indeg.mean()),
                         nk_true=float(nk[gt].mean()), nk_true_zero=float((nk[gt] == 0).mean()),
                         base_nk_zero=float((nk == 0).mean()), lid=float(np.median(lid))))
        log(f"    {name}: recall {sets[-1]['recall']:.3f} ndis {sets[-1]['ndis']:.0f} "
            f"in-degree of true nn {sets[-1]['indeg_true']:.1f} (base {sets[-1]['indeg_base']:.1f}) "
            f"N_k of true nn {sets[-1]['nk_true']:.1f} anti-hub share {sets[-1]['nk_true_zero']:.3f}")
        faiss.omp_set_num_threads(C["threads"])
    append_csv(QCSV, rows)
    append_csv(SCSV, sets)
    faiss.omp_set_num_threads(C["threads"])


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a2_mechanism_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = {key[0] for key in done_keys(SCSV, ["data"])}
    seed = C["seed"]
    if "synthetic" not in done:
        S = C["synthetic"]
        rng = np.random.default_rng([seed, 2])                         # same data as Week 2 E4
        M = Clusters(S["clusters"], S["dim"], S["sigma"], rng)
        base = M.sample(S["n_base"], rng)
        u = rng.standard_normal(S["dim"]).astype(np.float32); u /= np.linalg.norm(u)
        q = {f"shift_{s}": M.shifted(S["n_queries"], s, u, rng) for s in S["shifts"]}
        q |= {f"between_{x}": M.between(S["n_queries"], x, rng) for x in S["mixes"]}
        print(time.strftime('%H:%M:%S'), "synthetic", flush=True)
        analyse("synthetic", base, q)
    if "msmarco" not in done:
        print(time.strftime('%H:%M:%S'), "msmarco", flush=True)
        D = load_msmarco(C["msmarco"]["n_base"], C["msmarco"]["n_queries"], seed=seed)
        analyse("msmarco", D.base, {"ID": D.q_id, "OOD": D.q_ood})
        del D
    S = C["dbpedia"]
    todo = [d for d in S["dims"] if f"dbpedia_{d}" not in done]
    if todo:
        base, Q = load_dbpedia(S["n_base"], S["n_queries"], seed=seed, n_files=S["n_files"])
        for d in todo:
            print(time.strftime('%H:%M:%S'), f"dbpedia {d}", flush=True)
            Bd = base if d == base.shape[1] else truncate(base, d)
            analyse(f"dbpedia_{d}", Bd, {"ID": truncate(Q, d)})
            del Bd
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
