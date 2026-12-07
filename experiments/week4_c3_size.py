"""Week 4, condition C3: dataset size on real data.

MS MARCO with Cohere embed-english-v3.0, n = 12,500 to 200,000 passages. For each seed one
random 200k sample is drawn (as in Week 2) and the smaller bases are its prefixes, so the
sets are nested and only n changes. Every size is measured with the shared
`knnfail.bench.evaluate` (no trees: they already failed at 32 dims in Week 2), for the
held out passages (ID) and the real Bing questions (OOD), plus the LSH exponent rho.

Questions:
* HNSW: does the ef needed for recall 0.9 grow with n, and faster for OOD queries?
* LSH: theory says the best LSH compares about n^rho points, a fraction n^(rho - 1) of the
  data. Does the measured fraction for recall 0.9 fall at that rate as n grows?
* Exact: brute force throughput falls as 1/n, the reference cost.

400k is left out: loading it needs about 5 GB at peak and WSL sees 7.8 GB."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from knnfail.bench import append_csv, done_keys, evaluate    # noqa: E402
from knnfail.data import load_msmarco                        # noqa: E402
from knnfail.runinfo import run_info                         # noqa: E402
from week3_lsh_rho import rho_stats                          # noqa: E402

CONFIG = dict(seeds=[0, 1, 2], sizes=[12_500, 25_000, 50_000, 100_000, 200_000], n_queries=1_000)
OUT = ROOT / "results" / "week4"


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c3_size_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(OUT / "c3_size_points.csv", ["seed", "n"])
    for seed in C["seeds"]:
        todo = [n for n in C["sizes"] if (str(seed), str(n)) not in done]
        if not todo:
            continue
        print(f"{time.strftime('%H:%M:%S')} seed={seed} loading", flush=True)
        S = load_msmarco(max(C["sizes"]), C["n_queries"], seed=seed)
        Q = {"ID": S.q_id, "OOD": S.q_ood}
        for n in todo:
            t = time.perf_counter()
            print(f"{time.strftime('%H:%M:%S')} seed={seed} n={n}", flush=True)
            base = np.ascontiguousarray(S.base[:n])
            point, sweeps = evaluate(base, Q, cfg={"trees": False}, seed=seed)
            for p in point:
                p.update({f"lsh_{k}": v for k, v in rho_stats(base, Q[p["queries"]], seed).items() if k != "n"})
            tag = dict(exp="C3", seed=seed)
            append_csv(OUT / "c3_size_hnsw.csv", [tag | {"n": n} | r for r in sweeps["hnsw"]])
            append_csv(OUT / "c3_size_lsh.csv", [tag | {"n": n} | r for r in sweeps["lsh"]])
            append_csv(OUT / "c3_size_points.csv", [tag | p | {"seconds": time.perf_counter() - t} for p in point])
            del base
        del S, Q
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
