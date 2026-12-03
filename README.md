# Vector Search Failure Modes

**When does nearest neighbor search stop working, why, how badly, and what fixes it?**

Every retrieval augmented generation (RAG) system and vector database answers the same question
millions of times a day: which stored embeddings are closest to this query? Production systems use
approximate indexes such as HNSW and judge them by one average recall number, usually on benchmark
data where the queries look like the data. This project tests exact kNN, LSH and HNSW on embeddings
from a commercial model and on real user queries, and measures where each one breaks.

CS634 Data Mining term project, New Jersey Institute of Technology, Fall 2026 (Topic 4: When Nearest
Neighbor Methods Fail in High Dimensions).

![Recall vs speed for HNSW, LSH and brute force](results/week1/fig_tradeoff.png)

*Recall vs queries per second on one CPU thread. Dashed lines are real Bing queries, solid lines are
held out passages. HNSW stays fast but loses recall on real queries; LSH never beats a full scan here.*

## Key results so far (Week 1 baseline)

Setup: 200,000 MS MARCO passages embedded with Cohere `embed-english-v3.0` (1024 dimensions),
1,000 in distribution (ID) queries and 1,000 out of distribution (OOD) queries, k = 10, seed 0,
one CPU thread. Ground truth from brute force agrees with FAISS on 100% of checked neighbors.

| Method (setting) | Recall@10 ID | Recall@10 OOD | Queries/s | Index memory |
|---|---:|---:|---:|---:|
| Brute force | 1.000 | 1.000 | 22 | none |
| HNSW, ef = 32 | 0.951 | 0.904 | 3,100 to 3,400 | 30 MB |
| HNSW, ef = 128 | 0.992 | 0.969 | 1,100 | 30 MB |
| LSH, K = 8 bits, L = 64 tables | 0.963 | 0.910 | 9 to 13 | 54 MB |
| LSH, K = 12 bits, L = 256 tables | 0.925 | 0.850 | 23 | 242 MB |

What the baseline shows:

* **Exact trees fail early.** After PCA to d dimensions the KD tree is 280 times faster than brute
  force at d = 2, 22 times at d = 8, 3.5 times at d = 16, and no faster from d = 32 on.
* **LSH turns into a linear scan.** Reaching recall 0.9 requires comparing 19% (ID) to 35% (OOD) of
  all vectors. Theoretical recall from the true neighbors' angles matches the measured recall within
  0.06 at all 60 settings, so this is a property of the data and not a bug: true neighbors have
  cosine similarity of only about 0.55 to 0.7.
* **Real user queries are harder for HNSW.** At ef = 32 recall drops from 0.951 to 0.904, and the
  share of queries with recall below 0.5 rises from 0.8% to 4.3%.
* **Local intrinsic dimension predicts which queries fail.** Per query recall falls as LID rises
  (Spearman rho of about minus 0.5). For real queries, recall is 0.99 in the lowest LID quarter
  and 0.80 in the highest.

| Difficulty measure (median) | ID queries | OOD queries |
|---|---:|---:|
| Relative contrast (mean distance over nearest neighbor distance) | 1.65 | 1.47 |
| Local intrinsic dimension (MLE, k = 20) | 21 | 30 |
| Cosine similarity to the true nearest neighbor | 0.69 | 0.58 |

## Week 2 results: controlled failure experiments

118 settings, each measured the same way (ground truth, relative contrast, LID, hubness, tree
speedup, full HNSW ef sweep, full LSH grid). Synthetic runs use 100,000 points and 3 seeds.

![Dimension sweeps](results/week2/fig_c1_synthetic.png)

* **Intrinsic dimension decides, ambient dimension does not.** On Gaussian data HNSW recall at
  ef = 32 falls from 1.00 at d = 8 to 0.32 at d = 64 and 0.02 at d = 1024, and LSH must compare
  77% of the data for recall 0.9 at d = 1024. Data with intrinsic dimension 8 stays easy for
  every method all the way to 1024 ambient dimensions.
* **Truncating real embeddings does not reduce intrinsic dimension.** DBpedia vectors cut from
  3072 to 64 dimensions keep LID near 29. HNSW gets worse (recall 0.92 to 0.79), and exact search
  at 64 dimensions finds only 22% of the full dimension neighbors.
* **Query shift hits HNSW hardest.** Synthetic queries between two clusters drop HNSW recall from
  0.91 to 0.61 while LSH cost barely moves. Real Bing queries need about twice the ef of held out
  passages (36 vs 17) for recall 0.9, consistent over 3 seeds.
* **One measure explains most of it.** Across all settings, median LID has Spearman correlation
  of minus 0.89 with HNSW recall and 0.82 with the LSH cost.

![Everything vs LID](results/week2/fig_lid_explains.png)

## Week 3 results: why the failures happen and what helps

![Why](results/week3/fig_why.png)

* **LSH: the collision gap closes.** The LSH exponent rho (He, Kumar, Chang 2012), computed from
  the angle to the 10th neighbor and to a random point, orders the measured Week 2 LSH cost for
  all 118 settings (Spearman 0.94, relative contrast minus 0.93, LID 0.82) and puts every data set
  on one curve. Above rho = 0.4 the cost grows as e^(6.5 rho), slower than the asymptotic n^rho, so
  theory gets the order right but not the rate.
* **HNSW: the true neighbors of shifted queries are anti hubs.** In the same graph rebuilt in FAISS,
  28% of MS MARCO user questions have neighbors in the lowest hubness (N10) bin vs 13% of held out
  passages. Within a bin both query sets reach almost the same recall; only the lowest bin keeps a
  gap (0.79 vs 0.89). Not explained yet: synthetic queries shifted by s = 2, and DBpedia at 64
  dimensions (candidate cause for Week 4: rising base hubness).

![Mitigations](results/week3/fig_mitigations.png)

* **M1, PCA with exact rerank, fixes the truncation failure.** On DBpedia, HNSW on 256 PCA
  dimensions with a rerank of 50 candidates reaches recall 0.96 at 1,800 queries/s vs 0.965 at 940
  on all 3072 dimensions, with an index of 112 MB instead of 1,186 MB. It fails where predicted: on
  Gaussian data, and less help for user questions since the PCA is fit on passages.
* **M2, query directed multiprobe LSH, cuts the memory.** For recall 0.9 on MS MARCO, 4 tables
  with 32 probes replace 64 plain tables for passages (4 to 8 for questions), and compare less data.
* **M3, HNSW under query shift, helps little at equal speed.** M = 32 or 48 and 5,980 past user
  questions inserted as navigation only nodes both raise recall at ef = 32 (0.902 to 0.934 and
  0.917), but at equal queries per second the curves nearly coincide. Raising ef remains the main
  remedy.

## Research questions

| Condition | What we vary | Hypotheses |
|---|---|---|
| C1 Dimensionality | Ambient vs intrinsic dimension (synthetic data, and real embeddings truncated from 3072 to 64 dimensions) | Contrast falls and hubness rises with intrinsic dimension; LSH needs many more tables; HNSW needs a larger ef; trees lose their advantage beyond about 10 to 20 dimensions |
| C2 Query distribution shift | Held out passages vs real Bing questions, plus a controlled synthetic shift | HNSW recall drops for shifted queries; LSH follows relative contrast rather than the shift; exact search is the control |
| C3 Dataset size (if time allows) | 10k to 1M vectors | Build time, memory and latency scaling |

Week 3 tested three mitigations against the original setup (PCA with exact reranking, multiprobe
LSH, larger M and query bridges in the HNSW graph), each reported with its cost.

## Algorithms

| Algorithm | Implementation | Assumption we expect to break |
|---|---|---|
| Exact kNN | NumPy brute force, `scikit-learn` KD tree and Ball tree | The query ball crosses few regions of space; the nearest point is clearly nearer than a random one |
| LSH | Our own multi table random hyperplane SimHash (`src/knnfail/lsh.py`) | True neighbors are much closer in angle than typical points |
| HNSW | `hnswlib` | Greedy moves toward closer points lead to the true neighbors; queries look like the indexed data |

We wrote our own LSH because `faiss.IndexLSH` scans every binary code, so it cannot show bucket
behavior. Unit tests check it against the theoretical collision rate of 1 minus theta over pi.

## Repository layout

| Path | Contents |
|---|---|
| `src/knnfail/` | Python package: data loaders, LSH, metrics (ground truth, recall, relative contrast, LID, hubness), synthetic data generators, the shared evaluation (`bench.py`), run environment record |
| `experiments/` | One script per experiment; every setting is in `CONFIG` at the top of the script |
| `results/` | Outputs of every run (CSV, JSON summary with config and environment, logs, figures) |
| `deliverables/` | Weekly deliverables as submitted (Week 2 with grammar fixes only; Week 3 unchanged) |
| `docs/` | Data card, methodology and decision log |
| `scripts/download_data.py` | Downloads the embeddings and verifies their SHA256 sums |
| `tests/` | Sanity checks that separate code bugs from real algorithm limits |

## Reproduce

Tested with Python 3.13 on Linux (WSL2), Intel Core i7 11800H, 16 threads, 7.8 GB RAM.

```bash
git clone https://github.com/danijeun/vector-search-failure-modes.git
cd vector-search-failure-modes
python -m venv .venv && . .venv/bin/activate
make setup        # pinned dependencies + editable install of knnfail
make data         # about 4.6 GB (MS MARCO and DBpedia) into ~/data/cs634 (override with CS634_DATA), SHA256 checked
make test         # unit tests, no data needed
make week1        # baseline and LSH tuning, about 25 minutes on 16 threads
make week2        # C1 and C2 experiments, about 1.5 hours on 16 threads
make week3        # mechanisms and mitigations, about 2 hours on 16 threads
make figures      # rebuilds the figures from results/
```

| Result | Command | Output |
|---|---|---|
| HNSW, LSH, exact search and diagnostics | `python experiments/week1_baseline.py` | `results/week1/summary.json`, `hnsw.csv`, `lsh.csv`, `exact.csv` |
| Wider LSH sweep and theory check | `python experiments/week1_lsh_tuning.py` | `results/week1/lsh_tuning.csv` |
| Figures (Week 1) | `python experiments/week1_figures.py` | `results/week1/fig_*.png` |
| C1 synthetic (Gaussian and manifold sweeps) | `python experiments/week2_c1_synthetic.py` | `results/week2/c1_synthetic_*.csv` |
| C1 real (DBpedia truncation) | `python experiments/week2_c1_dbpedia.py` | `results/week2/c1_dbpedia_*.csv` |
| C2 synthetic (cluster shift) | `python experiments/week2_c2_synthetic.py` | `results/week2/c2_synthetic_*.csv` |
| C2 real (MS MARCO ID vs OOD, 3 seeds) | `python experiments/week2_c2_msmarco.py` | `results/week2/c2_msmarco_*.csv` |
| Figures (Week 2) | `python experiments/week2_figures.py` | `results/week2/fig_*.png` |
| LSH exponent rho for every Week 2 setting | `python experiments/week3_lsh_rho.py` | `results/week3/a1_lsh_rho.csv` |
| HNSW mechanism per query (FAISS graph, hubness) | `python experiments/week3_mechanism.py` | `results/week3/a2_mechanism_*.csv` |
| M1 PCA with exact rerank | `python experiments/week3_m1_pca.py` | `results/week3/m1_pca_*.csv` |
| M2 query directed multiprobe LSH | `python experiments/week3_m2_multiprobe.py` | `results/week3/m2_multiprobe.csv` |
| M3 larger M and query bridges in HNSW | `python experiments/week3_m3_hnsw.py` | `results/week3/m3_hnsw.csv` |
| Figures (Week 3) | `python experiments/week3_figures.py` | `results/week3/fig_*.png` |

Search latency is measured on one thread (BLAS limited with `threadpoolctl`, `hnswlib` set to one
thread), following ANN Benchmarks. Index builds use all cores and are reported separately. Each
method is compared over a full parameter sweep, so a failure only counts if it holds at every
tuned setting.

## Data

| Dataset | Use | License |
|---|---|---|
| MS MARCO passages and dev queries, embedded with Cohere `embed-english-v3.0` ([Hugging Face](https://huggingface.co/datasets/Cohere/beir-embed-english-v3)) | Main set; ID and OOD queries for C2 | MS MARCO: non commercial research only. Embeddings published by Cohere |
| DBpedia entities with OpenAI `text-embedding-3-large`, 3072 dimensions ([Hugging Face](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M)) | Real data part of C1 (dimension truncation) | Apache 2.0 (Qdrant) |
| Synthetic data (Gaussian, curved manifold, clusters) | Controlled intrinsic dimension, clusters and query shift | Generated in code (`src/knnfail/synthetic.py`) |

No data is stored in this repository. See [docs/data.md](docs/data.md) for sampling and the ID and
OOD query definitions.

## Weekly deliverables

| Week | Due | Deliverable | Status |
|---|---|---|---|
| 1 | Nov 16, 2026 | [Proposal and baseline](deliverables/week1/proposal.pdf) | Submitted |
| 2 | Nov 23, 2026 | [Experimental results](deliverables/week2/report.pdf) ([data and figures](results/week2/)) | Submitted |
| 3 | Nov 30, 2026 | [Explanations and mitigations](deliverables/week3/report.pdf) ([data and figures](results/week3/)) | Submitted |
| 4 | Dec 7, 2026 | Final report, code, 12 minute presentation | Planned |

## Team

Daniel Jeun and Akhilesh Kocherla, New Jersey Institute of Technology.

## Use of generative AI

We used Claude (Anthropic) through Claude Code to research the literature and datasets and to help
write code. We ran and checked every script ourselves; unit tests check the LSH and metrics against
known answers, and every reported number comes from our own runs in `results/`.

## References

* Aumüller, Bernhardsson, Faithfull (2020). ANN Benchmarks. Information Systems 87.
* Aumüller, Ceccarello (2021). The role of local dimensionality measures in benchmarking nearest neighbor search. Information Systems 101.
* Bajaj et al. (2016). MS MARCO. arXiv:1611.09268.
* Beyer, Goldstein, Ramakrishnan, Shaft (1999). When is "nearest neighbor" meaningful? ICDT.
* Charikar (2002). Similarity estimation techniques from rounding algorithms. STOC.
* Chen et al. (2024). RoarGraph: a projected bipartite graph for efficient cross modal approximate nearest neighbor search. VLDB.
* He, Kumar, Chang (2012). On the difficulty of nearest neighbor search. ICML.
* Jaiswal et al. (2022). OOD DiskANN: efficient and scalable graph ANNS for out of distribution queries. arXiv:2211.12850.
* Malkov, Yashunin (2018). Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. IEEE TPAMI.
* Radovanović, Nanopoulos, Ivanović (2010). Hubs in space. JMLR 11.
* Thakur et al. (2021). BEIR. NeurIPS Datasets and Benchmarks.
