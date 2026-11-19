"""Ground truth, recall and the data difficulty diagnostics used in the project.

All vectors here have unit length, so we rank by inner product. The Euclidean
distance used by the diagnostics is sqrt(2 - 2 * ip).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import skew


def exact_knn(base: np.ndarray, Q: np.ndarray, k: int, chunk: int = 512):
    """Brute force top k by inner product. Returns (ids, similarities)."""
    ids = np.empty((len(Q), k), dtype=np.int64)
    sims = np.empty((len(Q), k), dtype=np.float32)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ base.T
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, axis=1)
        o = np.argsort(-ps, axis=1)
        ids[s:s + chunk] = np.take_along_axis(part, o, axis=1)
        sims[s:s + chunk] = np.take_along_axis(ps, o, axis=1)
    return ids, sims


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> np.ndarray:
    """Per query recall@k = |found[:k] intersect truth[:k]| / k."""
    return np.array([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth)])


def ip_to_l2(sim: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(2.0 - 2.0 * sim, 0.0, None))


def relative_contrast(base: np.ndarray, Q: np.ndarray, nn_sim: np.ndarray,
                      n_ref: int = 10000, seed: int = 0) -> np.ndarray:
    """He, Kumar, Chang (ICML 2012): C_r = mean distance to the data / distance
    to the nearest neighbor, per query. Close to 1 means the nearest neighbor
    is hardly nearer than a random point (a hard query)."""
    rng = np.random.default_rng(seed)
    ref = base[rng.choice(len(base), size=min(n_ref, len(base)), replace=False)]
    mean_d = ip_to_l2(Q @ ref.T).mean(axis=1)
    return mean_d / np.maximum(ip_to_l2(nn_sim), 1e-12)


def lid_mle(knn_sims: np.ndarray) -> np.ndarray:
    """Local intrinsic dimensionality per query, maximum likelihood estimator
    (Levina and Bickel 2004; Amsaleg et al. 2015) from its k nearest distances.
    If the query itself is in the base its zero distance must be dropped first."""
    d = np.maximum(ip_to_l2(knn_sims), 1e-12)
    dk = d[:, -1:]
    return -1.0 / np.mean(np.log(d[:, :-1] / dk), axis=1)


def hubness(knn_ids: np.ndarray, n_points: int) -> dict:
    """k occurrence N_k = how often each point appears in other points' kNN
    lists (Radovanovic et al. 2010). Hubness = skewness of N_k."""
    nk = np.bincount(knn_ids.ravel(), minlength=n_points)
    top1 = np.sort(nk)[::-1][: max(1, n_points // 100)].sum() / nk.sum()
    return {
        "skew": float(skew(nk)),
        "max": int(nk.max()),
        "frac_never": float((nk == 0).mean()),
        "top1pct_share": float(top1),   # share of all kNN slots taken by the top 1% of points
    }
