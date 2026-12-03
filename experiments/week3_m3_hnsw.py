"""Week 3, mitigation M3 for HNSW under query shift.

(a) Bigger graph: M = 16, 32, 48 (efConstruction 200). Costs memory and build time.
(b) Query aware graph: after the base is built, insert a sample of past user queries as extra
    nodes and mark them deleted. hnswlib still walks through deleted nodes but never returns
    them, so they act only as bridges into the region where queries land. This is a simple
    version of the idea behind OOD-DiskANN (Jaiswal et al. 2022) and RoarGraph (Chen et al.
    2024): use the query distribution when building the graph.
    Control: insert the same number of extra passages (in distribution nodes). If those help
    as much, the gain comes from more nodes, not from where the nodes are.

Real data: MS MARCO, 200k passages; test = 1,000 held out passages (ID) and 1,000 Bing
questions (OOD); the other 5,980 dev questions are the pool of past queries. Synthetic:
the Week 2 cluster data, queries between clusters (mix 0.5) and shifted (s = 1.0).
Recall is always against the exact neighbors among the base points only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import hnswlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import _ef_for_target, append_csv, done_keys   # noqa: E402
from knnfail.data import load_msmarco                             # noqa: E402
from knnfail.metrics import exact_knn, recall_at_k                # noqa: E402
from knnfail.runinfo import run_info                              # noqa: E402
from knnfail.synthetic import Clusters                            # noqa: E402

CONFIG = dict(seeds=[0, 1, 2], k=10, efc=200, ef=[10, 16, 32, 64, 128, 256, 512],
              Ms=[16, 32, 48], extra=[1000, 2000, 5980],
              msmarco=dict(n_base=200_000, n_test=1_000, n_dev=6_980),
              synthetic=dict(n_base=100_000, n_test=500, clusters=100, dim=128, sigma=1.0,
                             kinds={"between": 0.5, "shift": 1.0}, extra=[1000, 2000, 5000]),
              build_threads=16)
OUT = ROOT / "results" / "week3"
CSV = OUT / "m3_hnsw.csv"


def build(base, M, seed, extra_cap=0):
    idx = hnswlib.Index(space="ip", dim=base.shape[1])
    idx.init_index(max_elements=len(base) + extra_cap, M=M, ef_construction=CONFIG["efc"], random_seed=seed)
    idx.set_num_threads(CONFIG["build_threads"])
    t = time.perf_counter(); idx.add_items(base, np.arange(len(base))); s = time.perf_counter() - t
    return idx, s


def add_bridges(idx, X, start):
    """Insert X as navigation only nodes with ids start.. and hide them from results."""
    ids = np.arange(start, start + len(X))
    idx.set_num_threads(CONFIG["build_threads"])
    t = time.perf_counter(); idx.add_items(X, ids); s = time.perf_counter() - t
    for i in ids:
        idx.mark_deleted(int(i))
    return s


def sweep(idx, tests, gt, tag, k):
    idx.set_num_threads(1)
    rows = []
    for name, Q in tests.items():
        efs, recs = [], []
        for ef in CONFIG["ef"]:
            idx.set_ef(max(ef, k))
            idx.knn_query(Q[:20], k=k)
            t = time.perf_counter(); I, _ = idx.knn_query(Q, k=k); el = time.perf_counter() - t
            r = recall_at_k(I, gt[name], k)
            rows.append(tag | dict(queries=name, ef=ef, recall=float(r.mean()),
                                   recall_p5=float(np.percentile(r, 5)),
                                   frac_below_0_5=float((r < 0.5).mean()), qps=len(Q) / el))
            efs.append(ef); recs.append(float(r.mean()))
        e = _ef_for_target(efs, recs, 0.9)
        for row in rows[-len(efs):]:
            row["ef_for_0_9"] = e
    append_csv(CSV, rows)
    msg = " ".join(f"{n}: r@32={[r['recall'] for r in rows if r['queries'] == n and r['ef'] == 32][0]:.3f} "
                   f"ef90={rows[[r['queries'] for r in rows].index(n)]['ef_for_0_9']:.0f}" for n in tests)
    print(f"  {tag['variant']}: {msg}", flush=True)


def run_variants(data, seed, base, tests, pool_q, pool_p, extras):
    """All variants for one dataset and seed. pool_q: past queries; pool_p: extra in
    distribution points for the control."""
    k, n = CONFIG["k"], len(base)
    gt = {name: exact_knn(base, Q, k)[0] for name, Q in tests.items()}
    common = dict(exp="M3", data=data, seed=seed)
    for M in CONFIG["Ms"]:
        idx, s = build(base, M, seed, extra_cap=max(extras) if M == 16 else 0)
        info = dict(M=M, n_extra=0, build_s=s, index_mb=idx.index_file_size() / 2**20)
        sweep(idx, tests, gt, common | info | dict(variant=f"M{M}"), k)
        if M == 16:                                   # (b) query aware, grown in steps
            prev, total = 0, s
            for e in extras:
                total += add_bridges(idx, pool_q[prev:e], n + prev)
                prev = e
                info = dict(M=16, n_extra=e, build_s=total, index_mb=idx.index_file_size() / 2**20)
                sweep(idx, tests, gt, common | info | dict(variant=f"M16+q{e}"), k)
        del idx
    idx, s = build(base, 16, seed, extra_cap=max(extras))   # control: extra passages
    s += add_bridges(idx, pool_p[:max(extras)], n)
    info = dict(M=16, n_extra=max(extras), build_s=s, index_mb=idx.index_file_size() / 2**20)
    sweep(idx, tests, gt, common | info | dict(variant=f"M16+p{max(extras)}"), k)
    del idx


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m3_hnsw_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(CSV, ["data", "seed"])
    for seed in C["seeds"]:
        if ("synthetic_shift", str(seed)) not in done:
            print(f"{time.strftime('%H:%M:%S')} synthetic seed={seed}", flush=True)
            S = C["synthetic"]
            rng = np.random.default_rng([seed, 2])          # same data as Week 2 E4
            Mx = Clusters(S["clusters"], S["dim"], S["sigma"], rng)
            base = Mx.sample(S["n_base"], rng)
            u = rng.standard_normal(S["dim"]).astype(np.float32); u /= np.linalg.norm(u)
            m = S["n_test"] + max(S["extra"])
            for kind, lvl in S["kinds"].items():
                Q = Mx.between(m, lvl, rng) if kind == "between" else Mx.shifted(m, lvl, u, rng)
                tests = {kind: Q[:S["n_test"]], "ID": Mx.sample(S["n_test"], rng)}
                pool_p = Mx.sample(max(S["extra"]), rng)
                run_variants(f"synthetic_{kind}", seed, base, tests, Q[S["n_test"]:], pool_p, S["extra"])
            del base
        if ("msmarco", str(seed)) not in done:
            print(f"{time.strftime('%H:%M:%S')} msmarco seed={seed}", flush=True)
            S = C["msmarco"]
            D = load_msmarco(S["n_base"], S["n_dev"], seed=seed)
            perm = np.random.default_rng([seed, 3]).permutation(len(D.q_ood))
            q_test, q_pool = D.q_ood[perm[:S["n_test"]]], D.q_ood[perm[S["n_test"]:]]
            tests = {"ID": D.q_id[:S["n_test"]], "OOD": q_test}
            run_variants("msmarco", seed, D.base, tests, q_pool, D.q_id[S["n_test"]:], C["extra"])
            del D
    print("done", flush=True)


if __name__ == "__main__":
    main()
