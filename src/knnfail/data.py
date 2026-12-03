"""Data loading for the MS MARCO / Cohere embed-english-v3.0 vectors.

Source: huggingface.co/datasets/Cohere/beir-embed-english-v3 (folder msmarco/).
Every vector has 1024 float32 values and unit length, so inner product,
cosine similarity and Euclidean distance all give the same neighbor ranking.

Two kinds of queries:
  * ID (in distribution): passages from the same shard that are NOT in the base
    set. They were embedded with input_type="search_document", like the base.
  * OOD (out of distribution): real Bing user questions from the MS MARCO dev
    set, embedded with input_type="search_query". Same model, same topic mix,
    but a different kind of text and a different encoder mode. This is the
    query distribution a real RAG system sees.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA_DIR = Path(os.environ.get("CS634_DATA", Path.home() / "data" / "cs634"))
MSMARCO = DATA_DIR / "msmarco"
CORPUS_FILE = MSMARCO / "corpus_0000.parquet"      # first 1,000,000 passages
QUERIES_FILE = MSMARCO / "queries_dev.parquet"     # 6,980 dev queries


@dataclass
class Split:
    base: np.ndarray        # (n, d) float32, the indexed vectors
    base_ids: np.ndarray    # passage ids (strings)
    q_id: np.ndarray        # (m, d) in distribution queries
    q_ood: np.ndarray       # (m, d) real user queries
    q_ood_text: list
    q_ood_rows: np.ndarray | None = None   # row numbers of the OOD queries in queries_dev


def _emb_to_numpy(col) -> np.ndarray:
    """list<float> arrow column -> (rows, d) float32 without Python loops."""
    col = col.combine_chunks()
    d = len(col[0])
    return col.values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, d)


def load_msmarco(n_base: int, n_queries: int, seed: int = 0) -> Split:
    """Sample n_base passages + n_queries held out passages from shard 0,
    and n_queries real dev queries. Reads one row group at a time so peak
    memory stays near the size of the sample, not the 4 GB shard.

    Passage ids in MS MARCO come in blocks of about 10 per original Bing
    query, so we sample rows uniformly across all 100 row groups rather than
    taking a contiguous slice.
    """
    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(CORPUS_FILE)
    total = pf.metadata.num_rows
    need = n_base + n_queries
    if need > total:
        raise ValueError(f"asked for {need} rows, shard has {total}")
    chosen = np.sort(rng.choice(total, size=need, replace=False))

    parts, ids, start = [], [], 0
    for g in range(pf.num_row_groups):
        rows = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(chosen, [start, start + rows])
        if hi > lo:
            local = chosen[lo:hi] - start
            t = pf.read_row_group(g, columns=["_id", "emb"]).take(local)
            parts.append(_emb_to_numpy(t.column("emb")))
            ids.append(np.asarray(t.column("_id").to_pylist()))
        start += rows
    X = np.concatenate(parts)
    pid = np.concatenate(ids)

    perm = rng.permutation(len(X))           # random base / query assignment
    base_idx, q_idx = perm[:n_base], perm[n_base:]

    qt = pq.read_table(QUERIES_FILE, columns=["text", "emb"])
    qsel = np.sort(rng.choice(qt.num_rows, size=min(n_queries, qt.num_rows), replace=False))
    qt = qt.take(qsel)
    return Split(
        base=np.ascontiguousarray(X[base_idx]),
        base_ids=pid[base_idx],
        q_id=np.ascontiguousarray(X[q_idx]),
        q_ood=_emb_to_numpy(qt.column("emb")),
        q_ood_text=qt.column("text").to_pylist(),
        q_ood_rows=qsel,
    )


DBPEDIA = DATA_DIR / "dbpedia"
DBPEDIA_COL = "text-embedding-3-large-3072-embedding"


def load_dbpedia(n_base: int, n_queries: int, seed: int = 0, n_files: int = 7):
    """DBpedia entities embedded with OpenAI text-embedding-3-large (3072 dims, unit length).
    Uses the first n_files of the 63 published files (15,874 rows each) and splits a random
    sample into base and held out queries. Returns (base, queries) as float32."""
    files = sorted(DBPEDIA.glob("train-*.parquet"))[:n_files]
    if len(files) < n_files:
        raise FileNotFoundError(f"need {n_files} DBpedia files in {DBPEDIA}; run scripts/download_data.py")
    X = np.concatenate([_emb_to_numpy(pq.read_table(f, columns=[DBPEDIA_COL]).column(0)) for f in files])
    need = n_base + n_queries
    if need > len(X):
        raise ValueError(f"asked for {need} rows, have {len(X)}")
    perm = np.random.default_rng(seed).permutation(len(X))[:need]
    return np.ascontiguousarray(X[perm[:n_base]]), np.ascontiguousarray(X[perm[n_base:]])


def truncate(X: np.ndarray, d: int) -> np.ndarray:
    """Matryoshka truncation: keep the first d values and renormalize, which is what the
    OpenAI API `dimensions` parameter does."""
    Y = np.ascontiguousarray(X[:, :d])
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)
