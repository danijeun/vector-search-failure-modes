"""Week 3, mitigation M1: reduce dimensions with PCA, search in r dims, then rerank the top C
candidates with the full vectors.

Week 2 found that cutting OpenAI embeddings to fewer dimensions (Matryoshka truncation) keeps
LID at about 29 and loses most of the true neighbors (exact search at 64 dims returns 22% of
the 3072 dim neighbors). Here we ask whether a better projection (PCA, fit on the base) plus
an exact rerank of a short candidate list recovers them, and at what cost.

Part 1 (exact, no index): recall@10 against the full dimension neighbors after exact search
in r dims and reranking the top C, for truncation and PCA. Also run on two controls where we
expect it to fail: Gaussian data (intrinsic = ambient, nothing for PCA to drop) and MS MARCO
user questions (OOD; the PCA is fit on passages, so it may drop the directions queries use).
Part 2 (HNSW): HNSW on full DBpedia vectors vs HNSW on r dims + rerank, recall vs single
thread QPS (rerank time included), index memory and build time."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import hnswlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from knnfail.bench import append_csv, done_keys                    # noqa: E402
from knnfail.data import load_dbpedia, load_msmarco, truncate      # noqa: E402
from knnfail.metrics import exact_knn, recall_at_k                 # noqa: E402
from knnfail.runinfo import run_info                               # noqa: E402
from knnfail.synthetic import gaussian                             # noqa: E402

CONFIG = dict(seed=0, k=10, rerank=[10, 20, 50, 100, 200, 500],
              dbpedia=dict(n_base=100_000, n_queries=1_000, n_files=7, dims=[64, 128, 256, 512]),
              msmarco=dict(n_base=200_000, n_queries=1_000, dims=[64, 128, 256]),
              gaussian=dict(n_base=100_000, n_queries=500, d=256, dims=[32, 64, 128]),
              hnsw=dict(M=16, efc=200, dims=[128, 256], C=[50, 100],
                        ef=[10, 16, 32, 64, 128, 256, 512]),
              build_threads=16)
OUT = ROOT / "results" / "week3"
EXACT, HNSW = OUT / "m1_pca_exact.csv", OUT / "m1_pca_hnsw.csv"


class PCA:
    """PCA fit once on the base (covariance accumulated in float64 chunks to save memory);
    project(X, r) keeps the first r components."""

    def __init__(self, X, chunk=10_000):
        self.mu = X.mean(0)
        C = np.zeros((X.shape[1], X.shape[1]))
        for s in range(0, len(X), chunk):
            Xc = (X[s:s + chunk] - self.mu).astype(np.float64)
            C += Xc.T @ Xc
        w, V = np.linalg.eigh(C / len(X))
        self.w, self.V = w[::-1], V[:, ::-1].astype(np.float32)

    def kept(self, r):
        return float(self.w[:r].sum() / self.w.sum())

    def project(self, X, r):
        return np.ascontiguousarray((X - self.mu) @ self.V[:, :r])


def candidates_exact(Br, Qr, C, metric):
    """Exact top C in the reduced space (inner product for truncation, L2 for PCA)."""
    if metric == "ip":
        return exact_knn(Br, Qr, C)[0]
    out = np.empty((len(Qr), C), dtype=np.int64)
    bn = (Br ** 2).sum(1)
    for s in range(0, len(Qr), 256):
        D = bn[None, :] - 2 * Qr[s:s + 256] @ Br.T
        part = np.argpartition(D, C - 1, axis=1)[:, :C]
        out[s:s + 256] = np.take_along_axis(part, np.argsort(np.take_along_axis(D, part, 1), 1), 1)
    return out


def rerank(base, Q, cand, k):
    out = np.empty((len(Q), k), dtype=np.int64)
    for j in range(len(Q)):
        c = cand[j][cand[j] >= 0]
        out[j] = c[np.argsort(-(base[c] @ Q[j]))[:k]]
    return out


def part1(data, base, queries, dims):
    k, rows = CONFIG["k"], []
    truth = {name: exact_knn(base, Q, k)[0] for name, Q in queries.items()}
    pca = PCA(base)
    for r in dims:
        spaces = {"truncate": (truncate(base, r), {n: truncate(Q, r) for n, Q in queries.items()}, "ip"),
                  "pca": (pca.project(base, r), {n: pca.project(Q, r) for n, Q in queries.items()}, "l2")}
        for method, (Br, Qs, metric) in spaces.items():
            for name, Qr in Qs.items():
                cand = candidates_exact(Br, Qr, max(CONFIG["rerank"]), metric)
                for C in CONFIG["rerank"]:
                    rr = recall_at_k(rerank(base, queries[name], cand[:, :C], k), truth[name], k)
                    rows.append(dict(exp="M1", data=data, queries=name, method=method, r=r, C=C,
                                     var_kept=pca.kept(r) if method == "pca" else float("nan"),
                                     recall=float(rr.mean()), recall_p5=float(np.percentile(rr, 5))))
            got = {(x["queries"], x["C"]): x["recall"] for x in rows if x["method"] == method and x["r"] == r}
            msg = " ".join(f"{n}:" + "/".join(f"{got[(n, C)]:.2f}" for C in CONFIG["rerank"]) for n in Qs)
            print(f"  {data} {method} r={r} recall at C={CONFIG['rerank']} {msg}", flush=True)
    append_csv(EXACT, rows)


def timed_queries(idx, Qs, k, C, ef, base=None, Qfull=None, repeats=3):
    """Search Qs for C candidates at this ef; if base is given, rerank them with the full
    vectors Qfull. The timer covers search and rerank, one thread; QPS is the median of
    `repeats` runs because single runs were noisy."""
    idx.set_ef(max(ef, C))
    idx.knn_query(Qs[:20], k=C)
    rates = []
    for _ in range(repeats):
        t = time.perf_counter()
        I, _ = idx.knn_query(Qs, k=C)
        if base is not None:
            I = rerank(base, Qfull, I, k)
        rates.append(len(I) / (time.perf_counter() - t))
    return I, float(np.median(rates))


def part2(base, Q):
    H, k = CONFIG["hnsw"], CONFIG["k"]
    truth = exact_knn(base, Q, k)[0]
    rows = []

    def build(X, space):
        idx = hnswlib.Index(space=space, dim=X.shape[1])
        idx.init_index(max_elements=len(X), M=H["M"], ef_construction=H["efc"], random_seed=CONFIG["seed"])
        idx.set_num_threads(CONFIG["build_threads"])
        t = time.perf_counter(); idx.add_items(X, np.arange(len(X))); s = time.perf_counter() - t
        idx.set_num_threads(1)
        return idx, s

    def record(variant, r, C, idx, s, extra_mb, run):
        for ef in H["ef"]:
            if ef < C and C > k:
                continue
            I, qps = run(ef)
            rr = recall_at_k(I, truth, k)
            rows.append(dict(exp="M1", data="dbpedia", variant=variant, r=r, C=C, ef=max(ef, C),
                             recall=float(rr.mean()), recall_p5=float(np.percentile(rr, 5)), qps=qps,
                             build_s=s, index_mb=idx.index_file_size() / 2**20, rerank_mb=extra_mb))
        best = [x for x in rows if x["variant"] == variant and x["C"] == C]
        print(f"  {variant} C={C}: " + " ".join(f"ef{x['ef']}:{x['recall']:.3f}@{x['qps']:.0f}" for x in best), flush=True)

    idx, s = build(base, "ip")
    record("full", base.shape[1], k, idx, s, 0.0,
           lambda ef: timed_queries(idx, Q, k, k, ef))
    idx = None  # free before the next build
    full_mb = base.nbytes / 2**20
    pca = PCA(base)
    for r in H["dims"]:
        for method, Br, Qr, space in [("truncate", truncate(base, r), truncate(Q, r), "ip"),
                                      ("pca", pca.project(base, r), pca.project(Q, r), "l2")]:
            idx, s = build(Br, space)
            for C in H["C"]:
                record(f"{method}{r}+rerank", r, C, idx, s, full_mb,
                       lambda ef, C=C: timed_queries(idx, Qr, k, C, ef, base=base, Qfull=Q))
            record(f"{method}{r}", r, k, idx, s, 0.0, lambda ef: timed_queries(idx, Qr, k, k, ef))
            idx = None  # free before the next build
    append_csv(HNSW, rows)


def main():
    C = CONFIG
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m1_pca_env.json").write_text(json.dumps({"config": C, "env": run_info(ROOT)}, indent=1))
    done = {key[0] for key in done_keys(EXACT, ["data"])}
    seed = C["seed"]
    if "gaussian" not in done:
        G = C["gaussian"]
        rng = np.random.default_rng([seed, G["d"], G["d"]])          # same data as Week 2 E1 d = 256
        base, Q = gaussian(G["n_base"], G["d"], rng), gaussian(G["n_queries"], G["d"], rng)
        print(time.strftime('%H:%M:%S'), "gaussian", flush=True)
        part1("gaussian", base, {"ID": Q}, G["dims"])
    if "msmarco" not in done:
        S = C["msmarco"]
        print(time.strftime('%H:%M:%S'), "msmarco", flush=True)
        D = load_msmarco(S["n_base"], S["n_queries"], seed=seed)
        part1("msmarco", D.base, {"ID": D.q_id, "OOD": D.q_ood}, S["dims"])
        del D
    S = C["dbpedia"]
    base, Q = load_dbpedia(S["n_base"], S["n_queries"], seed=seed, n_files=S["n_files"])
    if "dbpedia" not in done:
        print(time.strftime('%H:%M:%S'), "dbpedia exact", flush=True)
        part1("dbpedia", base, {"ID": Q}, S["dims"])
    if not HNSW.exists():
        print(time.strftime('%H:%M:%S'), "dbpedia hnsw", flush=True)
        part2(base, Q)
    print("done", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
