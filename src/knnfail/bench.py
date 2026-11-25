"""One evaluation of every algorithm and every diagnostic on one (base, query sets) setting.

Used by all Week 2 experiments so each point on every curve is measured the same way:

* ground truth by brute force (k = lid_k, so LID can be estimated from the same pass)
* diagnostics: relative contrast, LID, similarity to the nearest neighbor, base hubness
* exact: single thread brute force speed; KD and Ball tree speedup (optional)
* HNSW: one build, full ef sweep, single thread queries
* LSH: full (K, L) grid through first_hit_tables, cost = fraction of the data compared

Returns (point, sweeps): `point` holds one summary dict per query set; `sweeps` holds the
long HNSW and LSH tables that the figures draw curves from.
"""
from __future__ import annotations

import time

import hnswlib
import numpy as np
from sklearn.neighbors import BallTree, KDTree
from threadpoolctl import threadpool_limits

from .lsh import SimHashLSH, first_hit_tables, sweep_from_first_hit
from .metrics import exact_knn, hubness, lid_mle, recall_at_k, relative_contrast

DEFAULT = dict(
    k=10, lid_k=20, hub_points=5_000,
    hnsw_M=16, hnsw_efc=200, hnsw_ef=[10, 16, 32, 64, 128, 256, 512], hnsw_fixed_ef=32,
    lsh_bits=[4, 6, 8, 10, 12, 14], lsh_tables=[1, 2, 4, 8, 16, 32, 64, 128],
    lsh_queries=200, lsh_fixed=(10, 32),
    trees=True, tree_queries=50, brute_queries=100,
    target_recall=0.9, build_threads=16,
)


def _ef_for_target(efs, recalls, target):
    """Smallest ef reaching the target recall, interpolated on log(ef). NaN if never reached."""
    efs, recalls = np.asarray(efs, float), np.asarray(recalls, float)
    if recalls[0] >= target:
        return float(efs[0])
    for i in range(1, len(efs)):
        if recalls[i] >= target:
            f = (target - recalls[i - 1]) / max(recalls[i] - recalls[i - 1], 1e-12)
            return float(np.exp(np.log(efs[i - 1]) + f * (np.log(efs[i]) - np.log(efs[i - 1]))))
    return float("nan")


def _brute_qps(base, Q, k):
    with threadpool_limits(1):
        t = time.perf_counter()
        for q in Q:
            s = base @ q
            np.argpartition(-s, k)[:k]
        return len(Q) / (time.perf_counter() - t)


def _tree_speedups(base, Q, k):
    """Speedup of KD and Ball tree over a brute force scan written the same way
    (Euclidean, NumPy, one thread)."""
    out = {}
    with threadpool_limits(1):
        t = time.perf_counter()
        for q in Q:
            np.argpartition(((base - q) ** 2).sum(1), k)[:k]
        brute = time.perf_counter() - t
        for cls in (KDTree, BallTree):
            tree = cls(base, leaf_size=40)
            t = time.perf_counter(); tree.query(Q, k=k)
            out[f"{cls.__name__.lower()}_speedup"] = brute / (time.perf_counter() - t)
            del tree
    return out


def evaluate(base: np.ndarray, queries: dict[str, np.ndarray], cfg: dict | None = None,
             seed: int = 0, log=print):
    c = {**DEFAULT, **(cfg or {})}
    k, n, d = c["k"], len(base), base.shape[1]
    rng = np.random.default_rng(seed)
    point = {name: dict(n=n, dim=d, queries=name, n_queries=len(Q)) for name, Q in queries.items()}
    sweeps = {"hnsw": [], "lsh": []}

    # ground truth and diagnostics
    gt = {}
    for name, Q in queries.items():
        ids, sims = exact_knn(base, Q, c["lid_k"])
        gt[name] = ids
        rc = relative_contrast(base, Q, sims[:, 0], seed=seed)
        lid = lid_mle(sims)
        p = point[name]
        p.update(rc_median=float(np.median(rc)), rc_p5=float(np.percentile(rc, 5)),
                 lid_median=float(np.median(lid)), lid_mean=float(np.mean(lid)),
                 nn_sim_median=float(np.median(sims[:, 0])),
                 k_sim_median=float(np.median(sims[:, k - 1])))
    hp = rng.choice(n, min(c["hub_points"], n), replace=False)
    hub_ids, _ = exact_knn(base, base[hp], k + 1)
    hub_ids = np.array([r[r != i][:k] for r, i in zip(hub_ids, hp)])
    hub = hubness(hub_ids, n)
    for p in point.values():
        p.update(hub_skew=hub["skew"], hub_top1pct_share=hub["top1pct_share"])

    # exact
    first = next(iter(queries.values()))
    bq = _brute_qps(base, first[:c["brute_queries"]], k)
    for p in point.values():
        p["brute_qps"] = bq
    if c["trees"]:
        sp = _tree_speedups(base, first[:c["tree_queries"]], k)
        for p in point.values():
            p.update(sp)

    # HNSW
    index = hnswlib.Index(space="ip", dim=d)
    index.init_index(max_elements=n, M=c["hnsw_M"], ef_construction=c["hnsw_efc"], random_seed=seed)
    index.set_num_threads(c["build_threads"])
    t = time.perf_counter(); index.add_items(base, np.arange(n)); build_s = time.perf_counter() - t
    index.set_num_threads(1)
    for name, Q in queries.items():
        efs, recs = [], []
        for ef in c["hnsw_ef"]:
            index.set_ef(max(ef, k))
            index.knn_query(Q[:20], k=k)
            t = time.perf_counter(); I, _ = index.knn_query(Q, k=k); el = time.perf_counter() - t
            r = recall_at_k(I, gt[name], k)
            row = dict(queries=name, ef=ef, recall=float(r.mean()), recall_p5=float(np.percentile(r, 5)),
                       frac_below_0_5=float((r < 0.5).mean()), qps=len(Q) / el)
            sweeps["hnsw"].append(row); efs.append(ef); recs.append(row["recall"])
            if ef == c["hnsw_fixed_ef"]:
                point[name].update(hnsw_recall=row["recall"], hnsw_recall_p5=row["recall_p5"],
                                   hnsw_frac_below_0_5=row["frac_below_0_5"], hnsw_qps=row["qps"])
        ef_t = _ef_for_target(efs, recs, c["target_recall"])
        qps_t = float("nan")
        if not np.isnan(ef_t):
            index.set_ef(max(int(np.ceil(ef_t)), k))
            t = time.perf_counter(); index.knn_query(Q, k=k); qps_t = len(Q) / (time.perf_counter() - t)
        point[name].update(hnsw_build_s=build_s, hnsw_ef_for_target=ef_t,
                           hnsw_speedup_at_target=qps_t / bq)
    del index

    # LSH
    m = c["lsh_queries"]; Lmax = max(c["lsh_tables"]); fK, fL = c["lsh_fixed"]
    for K in c["lsh_bits"]:
        lsh = SimHashLSH(d, n_bits=K, n_tables=Lmax, seed=seed)
        lsh.X = base
        for name, Q in queries.items():
            fh = first_hit_tables(lsh, Q[:m])
            for row in sweep_from_first_hit(fh, gt[name][:m], k, c["lsh_tables"]):
                row.update(queries=name, K=K)
                sweeps["lsh"].append(row)
                if K == fK and row["L"] == fL:
                    point[name].update(lsh_recall=row["recall"], lsh_recall_p5=row["recall_p5"],
                                       lsh_cand_frac=row["cand_frac"])
            del fh
    for name in queries:
        ok = [r["cand_frac"] for r in sweeps["lsh"] if r["queries"] == name and r["recall"] >= c["target_recall"]]
        # cheapest setting that reaches the target; 1.0 means LSH can do no better than a full scan
        point[name]["lsh_cand_frac_for_target"] = float(min(ok)) if ok else 1.0

    for name in queries:
        log(f"  {name}: d={d} lid={point[name]['lid_median']:.1f} rc={point[name]['rc_median']:.3f} "
            f"hnsw@{c['hnsw_fixed_ef']}={point[name]['hnsw_recall']:.3f} "
            f"ef90={point[name]['hnsw_ef_for_target']:.0f} "
            f"lsh@{fK},{fL}={point[name]['lsh_recall']:.3f} "
            f"lsh_frac90={point[name]['lsh_cand_frac_for_target']:.3f}"
            + (f" kd={point[name]['kdtree_speedup']:.2f}x" if c["trees"] else ""))
    return list(point.values()), sweeps


def append_csv(path, rows: list[dict]) -> None:
    """Append rows to a CSV, writing the header the first time. Lets long runs save
    every point as it finishes, so a crash loses at most one point."""
    import csv
    from pathlib import Path
    path = Path(path)
    new = not path.exists()
    fields = list(rows[0])
    if not new:
        with open(path) as f:
            fields = next(csv.reader(f))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def done_keys(path, keys: list[str]) -> set[tuple]:
    """Key tuples already present in a points CSV, to resume an interrupted run."""
    import csv
    from pathlib import Path
    if not Path(path).exists():
        return set()
    with open(path) as f:
        return {tuple(str(r[k]) for k in keys) for r in csv.DictReader(f)}
