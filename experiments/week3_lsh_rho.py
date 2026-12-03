"""Week 3, why LSH fails: the LSH exponent rho for every Week 2 setting.

For SimHash, a pair at angle theta lands in the same bucket of one bit with probability
p = 1 - theta/pi. With p1 for a query and its k-th neighbor and p2 for the query and a random
point, LSH theory (Indyk and Motwani 1998) says the best (K, L) compares about n^rho points,
rho = ln p1 / ln p2. When the nearest neighbors are hardly nearer than random points (low
relative contrast) rho goes to 1 and LSH becomes a full scan.

This script regenerates every Week 2 setting from its seed (no index is built) and stores
rho per setting, measured on the same first 200 queries LSH used in Week 2. The figure
compares the Week 2 measured cost with n^(rho - 1)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from knnfail.bench import append_csv, done_keys                 # noqa: E402
from knnfail.data import load_dbpedia, load_msmarco, truncate   # noqa: E402
from knnfail.metrics import exact_knn                           # noqa: E402
from knnfail.runinfo import run_info                            # noqa: E402
from knnfail.synthetic import Clusters                          # noqa: E402
import week2_c1_dbpedia as w2d                                  # noqa: E402
import week2_c1_synthetic as w2s                                # noqa: E402
import week2_c2_msmarco as w2m                                  # noqa: E402
import week2_c2_synthetic as w2c                                # noqa: E402

CONFIG = dict(k=10, queries=200, n_ref=10_000)
OUT = ROOT / "results" / "week3"
CSV = OUT / "a1_lsh_rho.csv"
KEYS = ["exp", "seed", "setting", "queries"]


def rho_stats(base, Q, seed):
    k = CONFIG["k"]
    Q = Q[:CONFIG["queries"]]
    _, sims = exact_knn(base, Q, k)
    rng = np.random.default_rng(seed)
    ref = base[rng.choice(len(base), CONFIG["n_ref"], replace=False)]
    th_k = np.arccos(np.clip(sims[:, k - 1], -1, 1))
    th_r = np.median(np.arccos(np.clip(Q @ ref.T, -1, 1)), axis=1)
    p1, p2 = 1 - th_k / np.pi, 1 - th_r / np.pi
    rho = np.log(p1) / np.log(p2)
    return dict(n=len(base), rho_median=float(np.median(rho)), rho_mean=float(rho.mean()),
                theta_k_deg=float(np.degrees(np.median(th_k))),
                theta_rand_deg=float(np.degrees(np.median(th_r))))


def settings():
    """(exp, seed, setting, data loader) in the order of the Week 2 scripts."""
    for exp, seed, D, m in w2s.points():
        yield exp, seed, f"ambient={D},intrinsic={m}", lambda e=exp, s=seed, D=D, m=m: {"ID": w2s.make(e, s, D, m)}
    C = w2c.CONFIG
    for seed in C["seeds"]:
        def c2(seed=seed):
            rng = np.random.default_rng([seed, 2])
            M = Clusters(C["clusters"], C["dim"], C["sigma"], rng)
            base = M.sample(C["n_base"], rng)
            u = rng.standard_normal(C["dim"]).astype(np.float32); u /= np.linalg.norm(u)
            q = {f"shift_{s}": M.shifted(C["n_queries"], s, u, rng) for s in C["shifts"]}
            q |= {f"between_{x}": M.between(C["n_queries"], x, rng) for x in C["mixes"]}
            return {name: (base, Q) for name, Q in q.items()}
        yield "E4", seed, "clusters", c2
    yield "E3", w2d.CONFIG["seed"], "dbpedia", None
    for seed in w2m.CONFIG["seeds"]:
        def ms(seed=seed):
            S = load_msmarco(w2m.CONFIG["n_base"], w2m.CONFIG["n_queries"], seed=seed)
            return {"ID": (S.base, S.q_id), "OOD": (S.base, S.q_ood)}
        yield "E5", seed, "msmarco", ms


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a1_lsh_rho_env.json").write_text(json.dumps({"config": CONFIG, "env": run_info(ROOT)}, indent=1))
    done = {key[:3] for key in done_keys(CSV, KEYS)}
    for exp, seed, setting, load in settings():
        if (exp, str(seed), setting) in done:
            continue
        t = time.perf_counter()
        rows = []
        if exp == "E3":
            C = w2d.CONFIG
            base, Q = load_dbpedia(C["n_base"], C["n_queries"], seed=C["seed"], n_files=C["n_files"])
            for d in C["dims"]:
                rows.append(dict(exp=exp, seed=seed, setting=f"dim={d}", queries="ID")
                            | rho_stats(truncate(base, d), truncate(Q, d), seed))
            rows.append(dict(exp=exp, seed=seed, setting="dbpedia", queries="done"))   # resume marker
            del base, Q
        else:
            for name, (base, Q) in load().items():
                rows.append(dict(exp=exp, seed=seed, setting=setting, queries=name) | rho_stats(base, Q, seed))
        append_csv(CSV, rows)
        print(f"{time.strftime('%H:%M:%S')} {exp} seed={seed} {setting} {time.perf_counter() - t:.0f}s "
              + " ".join(f"{r['queries']}:{r.get('rho_median', float('nan')):.3f}" for r in rows), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
