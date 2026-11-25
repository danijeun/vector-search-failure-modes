"""Sanity checks that separate algorithm limits from implementation bugs.

Run: python -m pytest tests -q   (from the project root)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from knnfail.lsh import SimHashLSH, collision_prob          # noqa: E402
from knnfail.metrics import exact_knn, recall_at_k, lid_mle  # noqa: E402


def unit(X):
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def test_exact_knn_matches_float64():
    rng = np.random.default_rng(1)
    B, Q = unit(rng.standard_normal((3000, 64))), unit(rng.standard_normal((50, 64)))
    ids, _ = exact_knn(B, Q, 10)
    ref = np.argsort(-(Q.astype(np.float64) @ B.astype(np.float64).T), axis=1)[:, :10]
    assert recall_at_k(ids, ref, 10).mean() == 1.0


def test_simhash_collision_rate_matches_theory():
    """Empirical one bit collision rate at a known angle must equal 1 - theta/pi."""
    rng = np.random.default_rng(2)
    d, n = 128, 4000
    x = unit(rng.standard_normal((n, d)))
    noise = unit(rng.standard_normal((n, d)))
    for theta in (0.3, 0.8, 1.4):
        # y at exact angle theta from x
        noise_perp = unit(noise - (noise * x).sum(1, keepdims=True) * x)
        y = (np.cos(theta) * x + np.sin(theta) * noise_perp).astype(np.float32)
        lsh = SimHashLSH(d, n_bits=1, n_tables=1, seed=3)
        same = (lsh._keys(x, 0) == lsh._keys(y, 0)).mean()
        assert abs(same - (1 - theta / np.pi)) < 0.03, (theta, same)


def test_lsh_recall_goes_to_one_with_many_tables_on_easy_data():
    """Low intrinsic dimension + near duplicate queries: LSH must find the true neighbor."""
    rng = np.random.default_rng(4)
    B = unit(rng.standard_normal((5000, 8)) @ rng.standard_normal((8, 96)))
    Q = unit(B[:100] + 0.02 * rng.standard_normal((100, 96)))
    truth, _ = exact_knn(B, Q, 1)
    lsh = SimHashLSH(96, n_bits=12, n_tables=32, seed=5).fit(B)
    found, _ = lsh.search(Q, 1)
    assert recall_at_k(found, truth, 1).mean() >= 0.99


def test_lsh_with_zero_selectivity_is_brute_force():
    """One bit, many tables: every point is a candidate, so recall must be 1."""
    rng = np.random.default_rng(6)
    B, Q = unit(rng.standard_normal((2000, 32))), unit(rng.standard_normal((20, 32)))
    truth, _ = exact_knn(B, Q, 10)
    lsh = SimHashLSH(32, n_bits=1, n_tables=40, seed=7).fit(B)
    found, ncand = lsh.search(Q, 10)
    assert (ncand == 2000).all()
    assert recall_at_k(found, truth, 10).mean() == 1.0


def test_collision_prob_formula_limits():
    assert np.isclose(collision_prob(np.array([0.0]), 16, 4)[0], 1.0)
    assert collision_prob(np.array([np.pi / 2]), 16, 1)[0] < 1e-4


def test_lid_mle_recovers_known_dimension():
    """Uniform data in a 5 dim cube embedded in 200 dims: estimate near 5."""
    rng = np.random.default_rng(8)
    Z = rng.random((40000, 5)) @ rng.standard_normal((5, 200))
    Z = Z / np.linalg.norm(Z, axis=1).mean()          # keep distances small, avoid unit()
    # use raw L2 here via an inner product trick: center so norms vary little
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=21).fit(Z)
    d, _ = nn.kneighbors(Z[:500])
    d = d[:, 1:]                                      # drop self
    sims = 1.0 - d ** 2 / 2.0                         # lid_mle takes unit vector similarities
    lid = lid_mle(sims)
    assert 3.5 < np.median(lid) < 6.5, np.median(lid)


def test_run_info_records_environment():
    from knnfail.runinfo import run_info
    info = run_info(Path(__file__).resolve().parents[1])
    assert info["versions"]["numpy"] == np.__version__
    assert info["cpu_count"] and info["python"]


def test_first_hit_matches_search():
    from knnfail.lsh import first_hit_tables, sweep_from_first_hit
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3000, 32)).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[:40] + 0.3 * rng.standard_normal((40, 32)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    lsh = SimHashLSH(32, n_bits=6, n_tables=8, seed=1).fit(X)
    truth, _ = exact_knn(X, Q, 10)
    fh = first_hit_tables(lsh, Q)
    rows = sweep_from_first_hit(fh, truth, 10, [1, 3, 8])
    for row in rows:
        I, nc = lsh.search(Q, 10, n_tables=row["L"])
        assert abs(recall_at_k(I, truth, 10).mean() - row["recall"]) < 1e-12
        assert abs(nc.mean() / len(X) - row["cand_frac"]) < 1e-12


def test_manifold_has_requested_intrinsic_dimension():
    from knnfail.synthetic import Manifold
    rng = np.random.default_rng(0)
    for m, D in ((4, 256), (4, 32)):
        M = Manifold(m, D, rng)
        X, Q = M.sample(20000, rng), M.sample(200, rng)
        _, sims = exact_knn(X, Q, 20)
        assert 2.5 < np.median(lid_mle(sims)) < 6.5        # about m, whatever D is


def test_all_keys_matches_per_table_keys():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((500, 24)).astype(np.float32)
    lsh = SimHashLSH(24, n_bits=7, n_tables=5, seed=2)
    allk = lsh.all_keys(X, chunk=128)
    for t in range(5):
        assert np.array_equal(allk[:, t], lsh._keys(X, t))
