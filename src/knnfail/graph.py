"""Our own HNSW search over a FAISS HNSW graph, so the search can be inspected and its entry
point forced (Week 4).

FAISS builds the graph; `HNSWGraph` copies its links out and `search` repeats the standard
HNSW search (Malkov and Yashunin 2018): greedy moves on the upper levels from the global entry
point, then a beam search with a pool of ef on level 0. Similarity is the inner product, as
in the FAISS index. A unit test checks that the results match FAISS.

`search` also accepts `entry` to start level 0 at a chosen node (for example the query's true
nearest neighbor), skipping the upper levels, and returns which nodes it computed a distance
to, so we can see where the search spent its work."""
from __future__ import annotations

import heapq

import faiss
import numpy as np


class HNSWGraph:
    def __init__(self, index: faiss.IndexHNSWFlat, X: np.ndarray):
        h = index.hnsw
        self.X = X
        self.levels = faiss.vector_to_array(h.levels).astype(np.int64)   # number of levels per node
        off = faiss.vector_to_array(h.offsets).astype(np.int64)
        nb = faiss.vector_to_array(h.neighbors)
        self.entry_point = int(h.entry_point)
        self.max_level = int(h.max_level)
        self.links = []                                                  # links[l][node] -> array
        for lev in range(self.max_level + 1):
            a, b = h.cum_nb_neighbors(lev), h.cum_nb_neighbors(lev + 1)
            if lev == 0:
                L = nb[off[:-1, None] + a + np.arange(b - a)]
                self.links.append(L)                                     # dense (n, 2M), -1 padded
            else:
                nodes = np.flatnonzero(self.levels > lev)
                self.links.append({int(i): nb[off[i] + a: off[i] + b] for i in nodes})

    def _nbrs(self, lev, v):
        r = self.links[lev][v]
        return r[r >= 0]

    def search(self, q: np.ndarray, k: int, ef: int, entry: int | None = None):
        """Returns (top k ids, n distance computations, ids of every node a distance was
        computed to on level 0, the level 0 entry node)."""
        X, ndis = self.X, 0
        if entry is None:
            cur = self.entry_point
            dcur = float(X[cur] @ q); ndis += 1
            for lev in range(self.max_level, 0, -1):                     # greedy on upper levels
                moved = True
                while moved:
                    moved = False
                    nb = self._nbrs(lev, cur)
                    if len(nb) == 0:
                        break
                    s = X[nb] @ q; ndis += len(nb)
                    j = int(np.argmax(s))
                    if s[j] > dcur:
                        cur, dcur, moved = int(nb[j]), float(s[j]), True
        else:
            cur = int(entry)
            dcur = float(X[cur] @ q); ndis += 1
        entry0 = cur
        visited = {cur}
        evaluated = [cur]
        cand = [(-dcur, cur)]                    # max heap on similarity
        res = [(dcur, cur)]                      # min heap of the best ef
        while cand:
            ns, v = heapq.heappop(cand)
            if len(res) >= ef and -ns < res[0][0]:
                break
            nb = [u for u in self._nbrs(0, v) if u not in visited]
            if not nb:
                continue
            visited.update(nb)
            nb = np.asarray(nb)
            s = X[nb] @ q; ndis += len(nb)
            evaluated.extend(nb.tolist())
            for u, su in zip(nb.tolist(), s.tolist()):
                if len(res) < ef or su > res[0][0]:
                    heapq.heappush(cand, (-su, u))
                    heapq.heappush(res, (su, u))
                    if len(res) > ef:
                        heapq.heappop(res)
        top = [u for _, u in sorted(res, reverse=True)[:k]]
        return np.array(top), ndis, np.array(evaluated), entry0
