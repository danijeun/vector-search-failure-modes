"""Synthetic data with properties we choose, used to isolate causes that real data mixes.

All generators return float32 vectors of unit length, like the real embeddings, so the
same cosine kNN code runs on both.

* gaussian:  isotropic Gaussian in d dims, so intrinsic dimension = ambient dimension.
* manifold:  an m dimensional latent Gaussian pushed through a fixed random nonlinear map
             x = tanh(A z) into D dims. Intrinsic dimension stays m while ambient is D.
             (A purely linear map would be pointless: a rotation preserves every inner
             product, so ambient dimension could not matter by construction.)
* clusters:  a mixture of Gaussian clusters, the setting for query shift experiments.
"""
from __future__ import annotations

import numpy as np


def _unit(X: np.ndarray) -> np.ndarray:
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def gaussian(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    return _unit(rng.standard_normal((n, d), dtype=np.float32))


class Manifold:
    """m dimensional nonlinear manifold in D dims. Draw base and queries from the same
    instance so they share the map."""

    def __init__(self, m: int, D: int, rng: np.random.Generator):
        self.m, self.D = m, D
        self.A = (rng.standard_normal((m, D)) / np.sqrt(m)).astype(np.float32)
        self.b = (rng.standard_normal(D) * 0.5).astype(np.float32)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        Z = rng.standard_normal((n, self.m), dtype=np.float32)
        return _unit(np.tanh(Z @ self.A + self.b))


class Clusters:
    """Mixture of c Gaussian clusters in d dims. Centers are random unit vectors, each point is
    center + sigma * noise / sqrt(d), then normalized, so sigma sets cluster width relative to
    the distance between centers."""

    def __init__(self, c: int, d: int, sigma: float, rng: np.random.Generator):
        self.c, self.d, self.sigma = c, d, sigma
        self.centers = _unit(rng.standard_normal((c, d)))

    def sample(self, n: int, rng: np.random.Generator, return_labels: bool = False):
        lab = rng.integers(0, self.c, n)
        X = self.centers[lab] + self.sigma * rng.standard_normal((n, self.d), dtype=np.float32) / np.sqrt(self.d)
        return (_unit(X), lab) if return_labels else _unit(X)

    def shifted(self, n: int, shift: float, direction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """In distribution queries moved by `shift` along one fixed unit direction, the way
        query mode embeddings sit apart from document embeddings in real retrieval."""
        return _unit(self.sample(n, rng) + shift * direction[None, :])

    def between(self, n: int, mix: float, rng: np.random.Generator) -> np.ndarray:
        """Queries that blend points of two different clusters: mix = 0 is in distribution,
        mix = 0.5 lands halfway between clusters, where the base has few points."""
        Xa, la = self.sample(n, rng, return_labels=True)
        Xb, lb = self.sample(n, rng, return_labels=True)
        same = la == lb
        while same.any():
            Xb[same], lb[same] = self.sample(int(same.sum()), rng, return_labels=True)
            same = la == lb
        return _unit((1 - mix) * Xa + mix * Xb)


def centroid_cosine(A: np.ndarray, B: np.ndarray) -> float:
    a, b = A.mean(0), B.mean(0)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
