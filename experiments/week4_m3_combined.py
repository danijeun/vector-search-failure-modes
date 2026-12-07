"""Week 4, do the two HNSW mitigations add up? M = 32 together with 5,980 query bridges.

Same data, split and protocol as Week 3 M3 (`week3_m3_hnsw.py`): MS MARCO, 200k passages,
1,000 held out passages (ID) and 1,000 Bing questions (OOD) as tests, the other 5,980 dev
questions as the pool of past queries, 3 seeds. Variants: M16 and M32 (baselines, rebuilt so
every curve comes from one run), M16 + bridges, M32 + bridges. Recall vs queries per second,
build time and index size."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from knnfail.bench import done_keys                   # noqa: E402
from knnfail.data import load_msmarco                 # noqa: E402
from knnfail.metrics import exact_knn                 # noqa: E402
from knnfail.runinfo import run_info                  # noqa: E402
import week3_m3_hnsw as w3                            # noqa: E402

CONFIG = dict(seeds=w3.CONFIG["seeds"], k=10, Ms=[16, 32], n_bridges=5_980,
              msmarco=w3.CONFIG["msmarco"], ef=w3.CONFIG["ef"])
OUT = ROOT / "results" / "week4"
w3.CSV = OUT / "m3_combined.csv"                       # w3.sweep appends here


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m3_combined_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(w3.CSV, ["seed"])
    S = C["msmarco"]
    for seed in C["seeds"]:
        if (str(seed),) in done:
            continue
        print(f"{time.strftime('%H:%M:%S')} msmarco seed={seed}", flush=True)
        D = load_msmarco(S["n_base"], S["n_dev"], seed=seed)
        perm = np.random.default_rng([seed, 3]).permutation(len(D.q_ood))   # same split as Week 3
        q_test, q_pool = D.q_ood[perm[:S["n_test"]]], D.q_ood[perm[S["n_test"]:]]
        tests = {"ID": D.q_id[:S["n_test"]], "OOD": q_test}
        base, n, k = D.base, len(D.base), C["k"]
        gt = {name: exact_knn(base, Q, k)[0] for name, Q in tests.items()}
        common = dict(exp="M3c", data="msmarco", seed=seed)
        for M in C["Ms"]:
            idx, s = w3.build(base, M, seed, extra_cap=C["n_bridges"])
            info = dict(M=M, n_extra=0, build_s=s, index_mb=idx.index_file_size() / 2**20)
            w3.sweep(idx, tests, gt, common | info | dict(variant=f"M{M}"), k)
            s += w3.add_bridges(idx, q_pool[:C["n_bridges"]], n)
            info = dict(M=M, n_extra=C["n_bridges"], build_s=s, index_mb=idx.index_file_size() / 2**20)
            w3.sweep(idx, tests, gt, common | info | dict(variant=f"M{M}+q{C['n_bridges']}"), k)
            del idx
        del D, base
    print("done", flush=True)


if __name__ == "__main__":
    main()
