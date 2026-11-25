"""Week 2, C1 on real data: DBpedia entities with OpenAI text-embedding-3-large (3072 dims),
cut to fewer dimensions the way the OpenAI `dimensions` parameter does (keep the first d
values, renormalize). Companies do this to cut storage and search cost.

Two questions per dimension d:
  * index failure: how well do HNSW, LSH and trees find the exact neighbors at d?
  * representation loss: how many of the full 3072 dim neighbors does exact search at d
    still return? (recall of exact search at d against exact search at 3072)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys, evaluate    # noqa: E402
from knnfail.data import load_dbpedia, truncate               # noqa: E402
from knnfail.metrics import exact_knn, recall_at_k            # noqa: E402
from knnfail.runinfo import run_info                          # noqa: E402

CONFIG = dict(seed=0, n_base=100_000, n_queries=1_000, n_files=7, k=10,
              dims=[64, 128, 256, 512, 1024, 2048, 3072], trees_up_to=256)
OUT = ROOT / "results" / "week2"


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c1_dbpedia_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    t = time.perf_counter()
    base, Q = load_dbpedia(C["n_base"], C["n_queries"], seed=C["seed"], n_files=C["n_files"])
    print(f"loaded {base.shape} + {Q.shape} in {time.perf_counter() - t:.0f}s", flush=True)
    full_ids, _ = exact_knn(base, Q, C["k"])
    done = done_keys(OUT / "c1_dbpedia_points.csv", ["dim"])
    for d in C["dims"]:
        if (str(d),) in done:
            continue
        t = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S')} dim={d}", flush=True)
        Bd, Qd = truncate(base, d), truncate(Q, d)
        ids_d, _ = exact_knn(Bd, Qd, C["k"])
        kept = recall_at_k(ids_d, full_ids, C["k"])
        point, sweeps = evaluate(Bd, {"ID": Qd}, cfg={"trees": d <= C["trees_up_to"]}, seed=C["seed"])
        tag = dict(exp="E3", seed=C["seed"], dim=d)
        append_csv(OUT / "c1_dbpedia_hnsw.csv", [tag | r for r in sweeps["hnsw"]])
        append_csv(OUT / "c1_dbpedia_lsh.csv", [tag | r for r in sweeps["lsh"]])
        append_csv(OUT / "c1_dbpedia_points.csv", [
            tag | p | {"exact_recall_vs_3072": float(kept.mean()),
                       "exact_recall_vs_3072_p5": float(np.percentile(kept, 5)),
                       "seconds": time.perf_counter() - t} for p in point])
        del Bd, Qd
    print("done", flush=True)


if __name__ == "__main__":
    main()
