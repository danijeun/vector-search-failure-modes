"""Week 2, C1 on synthetic data: does search difficulty follow ambient or intrinsic dimension?

E1  Gaussian, intrinsic = ambient = d.
E2a Nonlinear manifold, intrinsic m varies, ambient fixed at 1024.
E2b Nonlinear manifold, intrinsic fixed at 8, ambient D varies.

If H1 holds, E2b curves stay flat while E1 and E2a fall, and every point lines up on one
curve when plotted against measured LID. Every point runs all algorithms and diagnostics
(knnfail.bench.evaluate) for 3 seeds. Results are appended as each point finishes, and a
rerun skips points that are already saved.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys, evaluate    # noqa: E402
from knnfail.runinfo import run_info                         # noqa: E402
from knnfail.synthetic import Manifold, gaussian             # noqa: E402

CONFIG = dict(
    seeds=[0, 1, 2], n_base=100_000, n_queries=500,
    E1_dims=[4, 8, 16, 32, 64, 128, 256, 512, 1024],     # d = 2 dropped: unit vectors sit on a circle and float32 ties make recall meaningless
    E2a_intrinsic=[2, 4, 8, 16, 32, 64], E2a_ambient=1024,
    E2b_intrinsic=8, E2b_ambient=[8, 16, 32, 64, 128, 256, 512, 1024],
)
OUT = ROOT / "results" / "week2"
KEYS = ["exp", "seed", "ambient", "intrinsic"]


def points():
    C = CONFIG
    for seed in C["seeds"]:
        for d in C["E1_dims"]:
            yield "E1", seed, d, d
        for m in C["E2a_intrinsic"]:
            yield "E2a", seed, C["E2a_ambient"], m
        for D in C["E2b_ambient"]:
            yield "E2b", seed, D, C["E2b_intrinsic"]


def make(exp, seed, ambient, intrinsic):
    rng = np.random.default_rng([seed, ambient, intrinsic])
    n, m = CONFIG["n_base"], CONFIG["n_queries"]
    if exp == "E1":
        return gaussian(n, ambient, rng), gaussian(m, ambient, rng)
    M = Manifold(intrinsic, ambient, rng)
    return M.sample(n, rng), M.sample(m, rng)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c1_synthetic_env.json").write_text(__import__("json").dumps(
        {"config": CONFIG, "env": run_info(ROOT)}, indent=1))
    done = done_keys(OUT / "c1_synthetic_points.csv", KEYS)
    for exp, seed, D, m in points():
        if (exp, str(seed), str(D), str(m)) in done:
            continue
        t = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S')} {exp} seed={seed} ambient={D} intrinsic={m}", flush=True)
        base, Q = make(exp, seed, D, m)
        point, sweeps = evaluate(base, {"ID": Q}, seed=seed)
        tag = dict(exp=exp, seed=seed, ambient=D, intrinsic=m)
        append_csv(OUT / "c1_synthetic_hnsw.csv", [tag | r for r in sweeps["hnsw"]])
        append_csv(OUT / "c1_synthetic_lsh.csv", [tag | r for r in sweeps["lsh"]])
        append_csv(OUT / "c1_synthetic_points.csv", [tag | p | {"seconds": time.perf_counter() - t}
                                                       for p in point])
    print("done", flush=True)


if __name__ == "__main__":
    main()
