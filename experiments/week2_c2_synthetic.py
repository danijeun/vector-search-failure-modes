"""Week 2, C2 on synthetic data: how does recall change as queries move away from the data?

Base: mixture of 100 Gaussian clusters in 128 dims (sigma 1.0, chosen so in distribution
queries have the same nearest neighbor similarity and relative contrast as MS MARCO held
out passages: about 0.65 and 1.7). One index per seed, many query sets:

  shift s:  in distribution queries moved by s along one fixed direction, then normalized,
            the way query mode embeddings sit apart from document embeddings.
  between:  blends of points from two different clusters (mix 0.5 = halfway), where the base
            has few points.

Everything except the queries stays fixed, so any change is caused by the shift.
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
from knnfail.runinfo import run_info                         # noqa: E402
from knnfail.synthetic import Clusters                       # noqa: E402

CONFIG = dict(seeds=[0, 1, 2], n_base=100_000, n_queries=500, clusters=100, dim=128, sigma=1.0,
              shifts=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], mixes=[0.1, 0.2, 0.3, 0.4, 0.5])
OUT = ROOT / "results" / "week2"


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c2_synthetic_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(OUT / "c2_synthetic_points.csv", ["seed"])
    for seed in C["seeds"]:
        if (str(seed),) in done:
            continue
        t = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S')} seed={seed}", flush=True)
        rng = np.random.default_rng([seed, 2])
        M = Clusters(C["clusters"], C["dim"], C["sigma"], rng)
        base = M.sample(C["n_base"], rng)
        u = rng.standard_normal(C["dim"]).astype(np.float32); u /= np.linalg.norm(u)
        queries = {f"shift_{s}": M.shifted(C["n_queries"], s, u, rng) for s in C["shifts"]}
        queries |= {f"between_{x}": M.between(C["n_queries"], x, rng) for x in C["mixes"]}
        point, sweeps = evaluate(base, queries, cfg={"trees": False}, seed=seed)

        def tag(name):
            kind, level = name.split("_")
            return dict(exp="E4", seed=seed, kind=kind, level=float(level))
        append_csv(OUT / "c2_synthetic_hnsw.csv", [tag(r["queries"]) | r for r in sweeps["hnsw"]])
        append_csv(OUT / "c2_synthetic_lsh.csv", [tag(r["queries"]) | r for r in sweeps["lsh"]])
        append_csv(OUT / "c2_synthetic_points.csv", [tag(p["queries"]) | p | {"seconds": time.perf_counter() - t}
                                                     for p in point])
    print("done", flush=True)


if __name__ == "__main__":
    main()
