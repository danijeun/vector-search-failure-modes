"""Week 1 baseline on MS MARCO passages embedded with Cohere embed-english-v3.0.

What it measures (k = 10, 200k base vectors, 1024 dims, unit length):
  1. Exact k-NN: brute force latency (1 thread), sklearn KD-tree / Ball tree vs
     brute force at the full 1024 dims and after PCA to fewer dims (C1 preview).
  2. HNSW (hnswlib): recall@10 and QPS over an ef sweep, ID vs OOD queries.
  3. LSH (our SimHash): recall@10, candidate fraction and QPS over K and L.
  4. Difficulty diagnostics for ID vs OOD queries: relative contrast,
     local intrinsic dimension, nearest neighbor similarity, base hubness.

Run from the project root:  python experiments/week1_baseline.py
Seeds and sizes are in CONFIG; every number in the proposal comes from here.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hnswlib                                              # noqa: E402
import faiss                                                # noqa: E402
from threadpoolctl import threadpool_limits                 # noqa: E402
from sklearn.decomposition import PCA                       # noqa: E402
from sklearn.neighbors import KDTree, BallTree              # noqa: E402

from knnfail.data import load_msmarco                           # noqa: E402
from knnfail.lsh import SimHashLSH                              # noqa: E402
from knnfail.runinfo import run_info                            # noqa: E402
from knnfail.metrics import (exact_knn, recall_at_k, relative_contrast,  # noqa: E402
                         lid_mle, hubness)

CONFIG = dict(
    seed=0, n_base=200_000, n_queries=1_000, k=10,
    hnsw_M=16, hnsw_efc=200, hnsw_ef=[10, 16, 32, 64, 128, 256, 512],
    lsh_bits=[12, 16, 20], lsh_tables=[1, 2, 4, 8, 16, 32, 64],
    lsh_queries=300,              # LSH query loop is Python, keep it bounded
    tree_queries=50, tree_dims=[2, 4, 8, 16, 32, 64, 128, 1024],
    lid_k=20, hub_points=20_000, build_threads=16,
)
OUT = ROOT / "results" / "week1"
OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def qps(fn, Q):
    t = time.perf_counter()
    fn(Q)
    return len(Q) / (time.perf_counter() - t)


def main():
    C = CONFIG
    k = C["k"]
    rng = np.random.default_rng(C["seed"])
    summary = {"config": C, "env": run_info(ROOT)}

    # ---------------------------------------------------------------- data
    t = time.perf_counter()
    S = load_msmarco(C["n_base"], C["n_queries"], seed=C["seed"])
    log(f"loaded base {S.base.shape}, ID {S.q_id.shape}, OOD {S.q_ood.shape} "
        f"in {time.perf_counter()-t:.1f}s")
    norms = np.linalg.norm(S.base[:1000], axis=1)
    summary["norm_range"] = [float(norms.min()), float(norms.max())]
    queries = {"ID": S.q_id, "OOD": S.q_ood}

    # -------------------------------------------------------- ground truth
    gt, gt_sim = {}, {}
    for name, Q in queries.items():
        gt[name], gt_sim[name] = exact_knn(S.base, Q, max(k, C["lid_k"]))
    # independent check with FAISS flat inner product index
    flat = faiss.IndexFlatIP(S.base.shape[1]); flat.add(S.base)
    for name, Q in queries.items():
        _, I = flat.search(Q[:200], k)
        agree = recall_at_k(I, gt[name], k).mean()
        summary[f"gt_check_faiss_{name}"] = float(agree)
        log(f"ground truth check vs FAISS ({name}): {agree:.4f}")
    del flat

    # ------------------------------------------------------- diagnostics
    diag = {}
    for name, Q in queries.items():
        rc = relative_contrast(S.base, Q, gt_sim[name][:, 0], seed=C["seed"])
        lid = lid_mle(gt_sim[name][:, :C["lid_k"]])
        diag[name] = dict(rc=rc, lid=lid, nn_sim=gt_sim[name][:, 0],
                          k10_sim=gt_sim[name][:, k - 1])
        np.save(OUT / f"diag_{name}.npy", np.stack([rc, lid, gt_sim[name][:, 0]]))
    # how spread out are the documents real queries retrieve? (N_10 over queries)
    for name in queries:
        diag[name]["retrieval_hubness"] = hubness(gt[name][:, :k], len(S.base))
    # base hubness: kNN of a sample of base points inside the base
    hp = rng.choice(len(S.base), C["hub_points"], replace=False)
    hub_ids, _ = exact_knn(S.base, S.base[hp], k + 1)
    hub_ids = np.array([r[r != i][:k] for r, i in zip(hub_ids, hp)])
    summary["base_hubness_sample"] = hubness(hub_ids, len(S.base))
    # mean query vs mean document direction: how far apart the two clouds sit
    mb = S.base.mean(0); mq = S.q_ood.mean(0)
    summary["centroid_cosine_base_vs_ood"] = float(mb @ mq / np.linalg.norm(mb) / np.linalg.norm(mq))
    summary["diagnostics"] = {
        n: {key: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                  "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
            for key, v in d.items() if isinstance(v, np.ndarray)}
        | {"retrieval_hubness": d["retrieval_hubness"]}
        for n, d in diag.items()}
    log("diagnostics", json.dumps(summary["diagnostics"], indent=1)[:900])

    # -------------------------------------------- exact k-NN, single thread
    rows_exact = []
    with threadpool_limits(1):
        Qb = S.q_id[:200]
        t = time.perf_counter()
        for q in Qb:
            s = S.base @ q
            np.argpartition(-s, k)[:k]
        rows_exact.append(dict(method="numpy brute force", dims=1024,
                               ms_per_query=1000 * (time.perf_counter() - t) / len(Qb)))
        # trees vs brute at several PCA dims (Euclidean on the projected vectors)
        pca = PCA(n_components=max(d for d in C["tree_dims"] if d < 1024),
                  random_state=C["seed"]).fit(S.base[:50_000])
        Zb_all = pca.transform(S.base).astype(np.float32)
        Zq_all = pca.transform(S.q_id[:C["tree_queries"]]).astype(np.float32)
        for d in C["tree_dims"]:
            Zb = S.base if d == 1024 else np.ascontiguousarray(Zb_all[:, :d])
            Zq = S.q_id[:C["tree_queries"]] if d == 1024 else np.ascontiguousarray(Zq_all[:, :d])
            row = dict(dims=d)
            t = time.perf_counter()
            for q in Zq:
                dd = ((Zb - q) ** 2).sum(1)
                np.argpartition(dd, k)[:k]
            row["brute_ms"] = 1000 * (time.perf_counter() - t) / len(Zq)
            for cls in (KDTree, BallTree):
                t = time.perf_counter(); tree = cls(Zb, leaf_size=40)
                row[f"{cls.__name__}_build_s"] = time.perf_counter() - t
                t = time.perf_counter(); tree.query(Zq, k=k)
                row[f"{cls.__name__}_ms"] = 1000 * (time.perf_counter() - t) / len(Zq)
                del tree
            row["pca_var_kept"] = 1.0 if d == 1024 else float(pca.explained_variance_ratio_[:d].sum())
            log("trees", row)
            rows_exact.append(row)
        del Zb_all
    summary["exact"] = rows_exact

    # ---------------------------------------------------------------- HNSW
    dim = S.base.shape[1]
    index = hnswlib.Index(space="ip", dim=dim)
    index.init_index(max_elements=len(S.base), M=C["hnsw_M"],
                     ef_construction=C["hnsw_efc"], random_seed=C["seed"])
    index.set_num_threads(C["build_threads"])
    t = time.perf_counter()
    index.add_items(S.base, np.arange(len(S.base)))
    build_s = time.perf_counter() - t
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "h.bin"; index.save_index(str(p)); idx_bytes = p.stat().st_size
    summary["hnsw_build"] = dict(seconds=build_s, threads=C["build_threads"],
                                 index_mb=idx_bytes / 1e6,
                                 graph_overhead_mb=(idx_bytes - S.base.nbytes) / 1e6)
    log("hnsw build", summary["hnsw_build"])
    index.set_num_threads(1)
    rows_hnsw = []
    for name, Q in queries.items():
        for ef in C["hnsw_ef"]:
            index.set_ef(max(ef, k))
            index.knn_query(Q[:50], k=k)                      # warm up
            t = time.perf_counter(); I, _ = index.knn_query(Q, k=k)
            el = time.perf_counter() - t
            r = recall_at_k(I, gt[name], k)
            rows_hnsw.append(dict(queries=name, ef=ef, recall=r.mean(),
                                  recall_p5=np.percentile(r, 5),
                                  frac_below_0_5=(r < 0.5).mean(), qps=len(Q) / el))
        log("hnsw", name, [(x["ef"], round(x["recall"], 3)) for x in rows_hnsw if x["queries"] == name])
    summary["hnsw"] = rows_hnsw
    # per query recall at a fixed budget, for the diagnostic scatter
    index.set_ef(32)
    for name, Q in queries.items():
        I, _ = index.knn_query(Q, k=k)
        np.save(OUT / f"hnsw_ef32_recall_{name}.npy", recall_at_k(I, gt[name], k))
    del index

    # ----------------------------------------------------------------- LSH
    rows_lsh = []
    nq = C["lsh_queries"]
    with threadpool_limits(1):
        for K in C["lsh_bits"]:
            t = time.perf_counter()
            lsh = SimHashLSH(dim, n_bits=K, n_tables=max(C["lsh_tables"]), seed=C["seed"]).fit(S.base)
            bsec = time.perf_counter() - t
            bs = lsh.bucket_sizes(0)
            for name, Q in queries.items():
                for L in C["lsh_tables"]:
                    t = time.perf_counter()
                    I, nc = lsh.search(Q[:nq], k, n_tables=L)
                    el = time.perf_counter() - t
                    r = recall_at_k(I, gt[name][:nq], k)
                    rows_lsh.append(dict(queries=name, K=K, L=L, recall=r.mean(),
                                         recall_p5=np.percentile(r, 5),
                                         cand_frac=nc.mean() / len(S.base), qps=nq / el,
                                         build_s_all_tables=bsec,
                                         mem_mb_L=lsh.memory_bytes() / 1e6 * L / lsh.L,
                                         buckets_t0=len(bs), max_bucket_t0=int(bs.max()),
                                         top1pct_bucket_share=float(np.sort(bs)[::-1][:max(1, len(bs)//100)].sum() / bs.sum())))
                log("lsh K", K, name, [(x["L"], round(x["recall"], 3), round(x["cand_frac"], 4))
                                        for x in rows_lsh if x["K"] == K and x["queries"] == name])
            del lsh
    summary["lsh"] = rows_lsh

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    import csv
    for nm, rows in (("exact", rows_exact), ("hnsw", rows_hnsw), ("lsh", rows_lsh)):
        keys = sorted({kk for r in rows for kk in r})
        with open(OUT / f"{nm}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    log("done ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
