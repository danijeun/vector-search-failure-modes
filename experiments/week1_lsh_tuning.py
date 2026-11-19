"""Wider LSH sweep so LSH gets a fairly tuned trade-off curve.

The first baseline used K in {12, 16, 20} and L <= 64, which never reached high
recall. Here K in {4, 6, 8, 10, 12} and L up to 256, same data, same seeds,
plus a check of LSH theory: predicted recall from the true neighbors' angles,
P(hit) = 1 - (1 - (1 - theta/pi)^K)^L, averaged over the 10 true neighbors.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from threadpoolctl import threadpool_limits              # noqa: E402
from knnfail.data import load_msmarco                        # noqa: E402
from knnfail.lsh import SimHashLSH, collision_prob           # noqa: E402
from knnfail.metrics import exact_knn, recall_at_k           # noqa: E402

CONFIG = dict(seed=0, n_base=200_000, n_queries=1_000, k=10, n_eval=300,
              bits=[4, 6, 8, 10, 12], tables=[1, 4, 16, 64, 128, 256])
OUT = ROOT / "results" / "week1"


def main():
    C = CONFIG; k = C["k"]; m = C["n_eval"]
    S = load_msmarco(C["n_base"], C["n_queries"], seed=C["seed"])   # identical sample
    queries = {"ID": S.q_id[:m], "OOD": S.q_ood[:m]}
    gt = {n: exact_knn(S.base, Q, k) for n, Q in queries.items()}
    # brute force speed on the same machine, 1 thread, for the cost axis
    with threadpool_limits(1):
        t = time.perf_counter()
        for q in queries["ID"]:
            s = S.base @ q; np.argpartition(-s, k)[:k]
        brute_qps = m / (time.perf_counter() - t)
    rows = []
    with threadpool_limits(1):
        for K in C["bits"]:
            lsh = SimHashLSH(S.base.shape[1], n_bits=K, n_tables=max(C["tables"]),
                             seed=C["seed"]).fit(S.base)
            for name, Q in queries.items():
                ids, sims = gt[name]
                theta = np.arccos(np.clip(sims, -1, 1))
                for L in C["tables"]:
                    t = time.perf_counter()
                    I, nc = lsh.search(Q, k, n_tables=L)
                    el = time.perf_counter() - t
                    r = recall_at_k(I, ids, k)
                    pred = collision_prob(theta, K, L).mean()
                    rows.append(dict(queries=name, K=K, L=L, recall=r.mean(),
                                     recall_p5=np.percentile(r, 5),
                                     predicted_recall=pred,
                                     cand_frac=nc.mean() / len(S.base), qps=m / el,
                                     brute_qps=brute_qps,
                                     mem_mb=lsh.memory_bytes() / 1e6 * L / lsh.L))
                print(K, name, [(x["L"], round(x["recall"], 3), round(x["predicted_recall"], 3),
                                 round(x["cand_frac"], 3)) for x in rows
                                if x["K"] == K and x["queries"] == name], flush=True)
            del lsh
    with open(OUT / "lsh_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("brute qps", brute_qps, "done", flush=True)


if __name__ == "__main__":
    main()
