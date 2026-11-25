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

    def all_keys(self, X: np.ndarray, n_tables: int | None = None, chunk: int = 16384) -> np.ndarray:
        """Keys of X in the first n_tables tables at once, shape (n, L). One wide matrix
        product instead of L narrow ones; same values as _keys."""
        L = self.L if n_tables is None else n_tables
        P = self.planes[:L].transpose(1, 0, 2).reshape(self.dim, L * self.K)
        out = np.empty((len(X), L), dtype=np.uint64)
        for s in range(0, len(X), chunk):
            bits = ((X[s:s + chunk] @ P) > 0).reshape(-1, L, self.K)
            out[s:s + chunk] = (bits.astype(np.uint64) * self._weights).sum(axis=2, dtype=np.uint64)
        return out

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


def first_hit_tables(lsh: SimHashLSH, Q: np.ndarray, n_tables: int | None = None,
                     ) -> np.ndarray:
    """For every (query, base point) pair, the index of the first table in which they
    share a bucket, or n_tables if they never do. Shape (m, n), int16.

    One pass answers every L at once: the candidate set of a query with L tables is
    {i : first_hit[q, i] < L}. Because candidates are reranked exactly, recall@k with
    L tables is the share of the true top k whose first hit is below L. This gives the
    same numbers as SimHashLSH.search for every L, much faster (tested)."""
    L = lsh.L if n_tables is None else n_tables
    if L > np.iinfo(np.int16).max:
        raise ValueError("too many tables for int16")
    out = np.full((len(Q), len(lsh.X)), L, dtype=np.int16)
    base_keys, q_keys = lsh.all_keys(lsh.X, L), lsh.all_keys(Q, L)
    for t in range(L - 1, -1, -1):              # reverse order so the smallest t wins
        keys = base_keys[:, t]
        order = np.argsort(keys, kind="stable")
        uniq, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
        qk = q_keys[:, t]
        pos = np.minimum(np.searchsorted(uniq, qk), len(uniq) - 1)
        for j in np.nonzero(uniq[pos] == qk)[0]:
            b = pos[j]
            out[j, order[starts[b]:starts[b] + counts[b]]] = t
    return out


def sweep_from_first_hit(first_hit: np.ndarray, truth: np.ndarray, k: int, tables) -> list[dict]:
    """Recall@k and fraction of the data compared, for each number of tables L."""
    n = first_hit.shape[1]
    fh_truth = np.take_along_axis(first_hit, truth[:, :k], axis=1)              # (m, k)
    rows = []
    for L in tables:
        r = (fh_truth < L).mean(axis=1)
        rows.append(dict(L=L, recall=float(r.mean()), recall_p5=float(np.percentile(r, 5)),
                         cand_frac=float((first_hit < L).sum(axis=1).mean() / n)))
    return rows
