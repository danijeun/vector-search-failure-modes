"""Week 3, mitigation M2: query directed multiprobe LSH (Lv et al., VLDB 2007) on MS MARCO.

Plain LSH needs many tables (memory) to reach recall 0.9 on real embeddings. Multiprobe also
looks in the T buckets nearest to the query in each table, so fewer tables may reach the same
recall. The trade: more buckets probed and possibly more points compared. Measured for the
same queries, same hyperplanes and same exact reranking as plain LSH (T = 1)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys                        # noqa: E402
from knnfail.data import load_msmarco                                  # noqa: E402
from knnfail.lsh import SimHashLSH, first_hit_multiprobe, sweep_from_first_hit  # noqa: E402
from knnfail.metrics import exact_knn                                  # noqa: E402
from knnfail.runinfo import run_info                                   # noqa: E402

CONFIG = dict(seeds=[0, 1, 2], n_base=200_000, n_queries=1_000, lsh_queries=200, k=10,
              bits=[8, 10, 12, 14, 16], tables=[1, 2, 4, 8, 16, 32, 64],
              probes=[1, 2, 4, 8, 16, 32], max_flips=2)
OUT = ROOT / "results" / "week3"


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m2_multiprobe_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = done_keys(OUT / "m2_multiprobe.csv", ["seed", "K"])
    Lmax, m, k = max(C["tables"]), C["lsh_queries"], C["k"]
    for seed in C["seeds"]:
        if all((str(seed), str(K)) in done for K in C["bits"]):
            continue
        S = load_msmarco(C["n_base"], C["n_queries"], seed=seed)
        queries = {"ID": S.q_id[:m], "OOD": S.q_ood[:m]}
        gt = {name: exact_knn(S.base, Q, k)[0] for name, Q in queries.items()}
        for K in C["bits"]:
            if (str(seed), str(K)) in done:
                continue
            t = time.perf_counter()
            lsh = SimHashLSH(S.base.shape[1], n_bits=K, n_tables=Lmax, seed=seed)
            lsh.X = S.base
            rows = []
            for name, Q in queries.items():
                fh = first_hit_multiprobe(lsh, Q, C["probes"], max_flips=C["max_flips"])
                for T, arr in fh.items():
                    for r in sweep_from_first_hit(arr, gt[name], k, C["tables"]):
                        rows.append(dict(exp="M2", seed=seed, queries=name, K=K, T=T) | r)
                del fh
            append_csv(OUT / "m2_multiprobe.csv", rows)
            best = {}
            for r in rows:
                if r["recall"] >= 0.9:
                    key = (r["queries"], r["T"])
                    best[key] = min(best.get(key, 99), r["L"])
            print(f"{time.strftime('%H:%M:%S')} seed={seed} K={K} {time.perf_counter() - t:.0f}s "
                  f"min L for 0.9: {dict(sorted(best.items()))}", flush=True)
        del S
    print("done", flush=True)


if __name__ == "__main__":
    main()
