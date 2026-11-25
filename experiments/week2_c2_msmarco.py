"""Week 2, C2 on real data: MS MARCO held out passages (ID) vs real Bing queries (OOD),
Cohere embed-english-v3.0, now with 3 seeds (each seed draws a new 200k sample and builds a
new index) so the ID vs OOD gap can be compared with seed to seed noise."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys, evaluate    # noqa: E402
from knnfail.data import load_msmarco                        # noqa: E402
from knnfail.runinfo import run_info                         # noqa: E402
from knnfail.synthetic import centroid_cosine                # noqa: E402

CONFIG = dict(seeds=[0, 1, 2], n_base=200_000, n_queries=1_000)
OUT = ROOT / "results" / "week2"


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c2_msmarco_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(OUT / "c2_msmarco_points.csv", ["seed"])
    for seed in C["seeds"]:
        if (str(seed),) in done:
            continue
        t = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S')} seed={seed}", flush=True)
        S = load_msmarco(C["n_base"], C["n_queries"], seed=seed)
        cc = centroid_cosine(S.base, S.q_ood)
        point, sweeps = evaluate(S.base, {"ID": S.q_id, "OOD": S.q_ood}, cfg={"trees": False}, seed=seed)
        tag = dict(exp="E5", seed=seed)
        append_csv(OUT / "c2_msmarco_hnsw.csv", [tag | r for r in sweeps["hnsw"]])
        append_csv(OUT / "c2_msmarco_lsh.csv", [tag | r for r in sweeps["lsh"]])
        append_csv(OUT / "c2_msmarco_points.csv", [tag | p | {"centroid_cosine_base_ood": cc,
                                                              "seconds": time.perf_counter() - t}
                                                   for p in point])
        del S
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
