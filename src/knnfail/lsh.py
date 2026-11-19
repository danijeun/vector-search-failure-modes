"""Multi table random hyperplane LSH (SimHash, Charikar 2002) for cosine distance.

We wrote our own because faiss.IndexLSH is not bucket LSH: it turns every
vector into a binary code and then scans ALL codes, so it never shows the
sublinear candidate behavior that LSH theory is about.

Index: L tables. Table t has K random hyperplanes; a vector's key in table t is
the K sign bits packed into one uint64. A query collects every base point that
shares its bucket in at least one table, then ranks those candidates by exact
inner product. Collision probability of one bit for two vectors at angle theta
is 1 - theta/pi, so for one table it is (1 - theta/pi)^K and for L tables
1 - (1 - (1 - theta/pi)^K)^L.
"""
from __future__ import annotations

import numpy as np


class SimHashLSH:
    def __init__(self, dim: int, n_bits: int, n_tables: int, seed: int = 0):
        if not 1 <= n_bits <= 64:
            raise ValueError("n_bits must be in 1..64 (keys are uint64)")
        self.K, self.L, self.dim = n_bits, n_tables, dim
        rng = np.random.default_rng(seed)
        # (L, d, K) Gaussian hyperplanes
        self.planes = rng.standard_normal((n_tables, dim, n_bits)).astype(np.float32)
        self._weights = (np.uint64(1) << np.arange(n_bits, dtype=np.uint64))

    # ---- hashing -------------------------------------------------------
    def _keys(self, X: np.ndarray, t: int) -> np.ndarray:
        bits = (X @ self.planes[t]) > 0                      # (n, K) bool
        return (bits.astype(np.uint64) * self._weights).sum(axis=1, dtype=np.uint64)

    # ---- build ---------------------------------------------------------
    def fit(self, X: np.ndarray) -> "SimHashLSH":
        self.X = X
        self.tables = []
        for t in range(self.L):
            keys = self._keys(X, t)
            order = np.argsort(keys, kind="stable")
            sk = keys[order]
            uniq, starts, counts = np.unique(sk, return_index=True, return_counts=True)
            self.tables.append((uniq, starts, counts, order.astype(np.int32)))
        return self

    def memory_bytes(self) -> int:
        """Index overhead on top of the raw vectors."""
        b = self.planes.nbytes
        for uniq, starts, counts, order in self.tables:
            b += uniq.nbytes + starts.nbytes + counts.nbytes + order.nbytes
        return b

    def bucket_sizes(self, t: int = 0) -> np.ndarray:
        return self.tables[t][2]

    # ---- query ---------------------------------------------------------
    def candidates(self, q: np.ndarray, n_tables: int | None = None) -> np.ndarray:
        L = self.L if n_tables is None else n_tables
        found = []
        for t in range(L):
            uniq, starts, counts, order = self.tables[t]
            key = self._keys(q[None, :], t)[0]
            i = np.searchsorted(uniq, key)
            if i < len(uniq) and uniq[i] == key:
                found.append(order[starts[i]:starts[i] + counts[i]])
        if not found:
            return np.empty(0, dtype=np.int32)
        return np.unique(np.concatenate(found))

    def search(self, Q: np.ndarray, k: int, n_tables: int | None = None):
        """Returns (ids (m,k) with -1 padding, n_candidates (m,))."""
        m = len(Q)
        out = np.full((m, k), -1, dtype=np.int64)
        ncand = np.zeros(m, dtype=np.int64)
        for j in range(m):
            c = self.candidates(Q[j], n_tables)
            ncand[j] = len(c)
            if len(c):
                s = self.X[c] @ Q[j]
                top = np.argsort(-s)[:k]
                out[j, :len(top)] = c[top]
        return out, ncand


def collision_prob(theta: np.ndarray, K: int, L: int) -> np.ndarray:
    """Theoretical probability that two vectors at angle theta share a bucket
    in at least one of L tables with K bits each."""
    p = 1.0 - theta / np.pi
    return 1.0 - (1.0 - p ** K) ** L
