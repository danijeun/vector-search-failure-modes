# Vector Search Failure Modes

**When does nearest neighbor search stop working, why, how badly, and what fixes it?**

Every retrieval augmented generation (RAG) system and vector database answers the same question
millions of times a day: which stored embeddings are closest to this query? Production systems use
approximate indexes such as HNSW and judge them by one average recall number, usually on benchmark
data where the queries look like the data. This project tests exact kNN, LSH and HNSW on embeddings
from two commercial models and on real user queries, and measures where each one breaks, why, and
which fixes hold up once their cost is counted.

CS634 Data Mining term project, New Jersey Institute of Technology, Fall 2026 (Topic 4: When Nearest
Neighbor Methods Fail in High Dimensions). **Final report: [reports/final_report.pdf](reports/final_report.pdf).**

## Main findings

Over 118 controlled settings on synthetic data and real embeddings (MS MARCO with Cohere
`embed-english-v3.0`, DBpedia with OpenAI `text-embedding-3-large`):

* **Intrinsic dimension decides, the number of columns does not.** On Gaussian data HNSW recall at
  ef = 32 falls from 1.00 at d = 8 to 0.02 at d = 1024; data with intrinsic dimension 8 stays easy
  up to 1024 columns. KD and Ball trees stop beating brute force once intrinsic dimension passes
  about 16. Median LID has Spearman correlation of minus 0.89 with HNSW recall across all settings.
* **Truncated embeddings do not get easier.** DBpedia vectors cut from 3072 to 64 dimensions keep
  LID near 29; HNSW recall falls from 0.92 to 0.79 and exact search keeps 22% of the true neighbors.
* **Real queries are harder, and the gap grows with size.** Bing questions need about twice the ef of
  held out passages for recall 0.9. From 12,500 to 200,000 passages that ef stays at 16 for passages
  but rises from 24 to 35 for questions.
* **LSH: the collision gap closes.** The LSH exponent rho orders the measured LSH cost of all 118
  settings (Spearman 0.94). Theory gets the order right but overstates the rate, including how much
  LSH gains from a larger base (2x measured vs 7x predicted).
* **HNSW: the true neighbors of hard queries are barely linked to each other.** Starting the search
  at the true nearest neighbor adds only 0.01 recall on real data. Recall rises from 0.58 for queries
  whose 10 true neighbors share 0 to 2 graph links to 0.99 with more than 20 (Spearman 0.68). Hubs
  are not the cause: centering the vectors cuts hubness but leaves recall unchanged.

![Where HNSW goes wrong](results/week4/fig_paths.png)

## Mitigations, with their cost

| Failure | Mitigation | Gain | Cost |
|---|---|---|---|
| Truncated embeddings | PCA to 256 dims + exact rerank of 50 | Recall 0.96 at 1,800 queries/s vs 0.965 at 940 on all 3072 dims; index 112 vs 1,186 MB | Full vectors still stored |
| LSH memory and cost | Query directed multiprobe (32 probes) | 4 to 8 tables instead of 64 for recall 0.9 | More bucket lookups |
| HNSW under query shift | M = 32, 5,980 past questions as navigation only nodes, or both | Recall at ef 32: 0.902 to 0.935, 0.919, 0.949 | Build +3% to +44%; **no gain at equal speed** |

For HNSW under query shift, raising ef is the only change that holds at equal queries per second.

## Repository layout

| Path | Contents |
|---|---|
| `reports/` | The four reports as submitted: Week 1 proposal, Week 2 and 3 progress reports, final report |
| `experiments/` | One script per experiment, named by week; every setting is in `CONFIG` at the top of the script |
| `results/` | Outputs of every run: CSV tables, the config and environment of each run (`*_env.json`), figures |
| `src/knnfail/` | Shared code: data loaders, our LSH, metrics (ground truth, recall, relative contrast, LID, hubness), synthetic data, the shared evaluation, our HNSW search over a FAISS graph |
| `scripts/download_data.py` | Downloads the embeddings and verifies their SHA256 sums |
| `tests/` | Unit tests that check the code against answers known from theory |
| `docs/` | Data card, methodology and decision log |

## Reproduce

Tested with Python 3.13 on Linux (WSL2), Intel Core i7 11800H, 16 threads, 7.8 GB RAM.

```bash
git clone https://github.com/danijeun/vector-search-failure-modes.git
cd vector-search-failure-modes
python -m venv .venv && . .venv/bin/activate
make setup        # pinned dependencies + editable install of knnfail
make data         # about 4.6 GB (MS MARCO and DBpedia) into ~/data/cs634 (override with CS634_DATA), SHA256 checked
make test         # unit tests, no data needed
make reproduce    # every experiment (weeks 1 to 4, about 5.5 hours on 16 threads) and every figure
make figures      # only rebuild the figures from results/
```

| Result | Script | Output |
|---|---|---|
| Baseline: HNSW, LSH, exact search, diagnostics | `week1_baseline.py`, `week1_lsh_tuning.py` | `results/week1/` |
| C1 dimension: Gaussian and manifold sweeps, DBpedia truncation | `week2_c1_synthetic.py`, `week2_c1_dbpedia.py` | `results/week2/c1_*` |
| C2 query shift: cluster shift, MS MARCO ID vs OOD (3 seeds) | `week2_c2_synthetic.py`, `week2_c2_msmarco.py` | `results/week2/c2_*` |
| Why LSH fails: exponent rho for every setting | `week3_lsh_rho.py` | `results/week3/a1_lsh_rho.csv` |
| Why HNSW fails: graph in-degree and hubness per query | `week3_mechanism.py` | `results/week3/a2_mechanism_*` |
| Mitigations: PCA + rerank, multiprobe LSH, larger M and query bridges | `week3_m1_pca.py`, `week3_m2_multiprobe.py`, `week3_m3_hnsw.py` | `results/week3/m*` |
| C3 dataset size (12.5k to 200k) | `week4_c3_size.py` | `results/week4/c3_size_*` |
| Search paths: start point test, links among neighbors, centering | `week4_paths.py` | `results/week4/a_paths_*`, `b_centering.csv` |
| M = 32 with query bridges | `week4_m3_combined.py` | `results/week4/m3_combined.csv` |
| Figures | `week{1,2,3,4}_figures.py` | `results/week*/fig_*.png` |

Search latency is measured on one thread (BLAS limited with `threadpoolctl`, `hnswlib` set to one
thread), following ANN Benchmarks. Index builds use all cores and are reported separately. Each
method is compared over a full parameter sweep, so a failure only counts if it holds at every
tuned setting. Our LSH is written in Python, so it is judged by the fraction of the data it
compares, not by wall clock time.

## Data

| Dataset | Use | License |
|---|---|---|
| MS MARCO passages and dev queries, embedded with Cohere `embed-english-v3.0` ([Hugging Face](https://huggingface.co/datasets/Cohere/beir-embed-english-v3)) | Main set; ID and OOD queries (C2), base size (C3) | MS MARCO: non commercial research only. Embeddings published by Cohere |
| DBpedia entities with OpenAI `text-embedding-3-large`, 3072 dimensions ([Hugging Face](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M)) | Real data part of C1 (dimension truncation) | Apache 2.0 (Qdrant) |
| Synthetic data (Gaussian, curved manifold, clusters) | Controlled intrinsic dimension, clusters and query shift | Generated in code (`src/knnfail/synthetic.py`) |

No data is stored in this repository. See [docs/data.md](docs/data.md) for sampling and the ID and
OOD query definitions.

## Reports

| Week | Report |
|---|---|
| 1 | [Proposal and baseline](reports/week1_proposal.pdf) |
| 2 | [Exposing algorithmic failures](reports/week2_report.pdf) (grammar fixes applied after submission, see [docs/decisions.md](docs/decisions.md)) |
| 3 | [Explaining and mitigating failures](reports/week3_report.pdf) |
| 4 | [Final report](reports/final_report.pdf) |

## Team

Daniel Jeun and Akhilesh Kocherla, New Jersey Institute of Technology.

## Use of generative AI

We used Claude (Anthropic) through Claude Code to research the literature and datasets and to help
write code. We ran and checked every script ourselves; unit tests check the LSH, the HNSW search
and the metrics against known answers, and every reported number comes from our own runs in
`results/`.

## References

* Aumüller, Bernhardsson, Faithfull (2020). ANN Benchmarks. Information Systems 87.
* Aumüller, Ceccarello (2021). The role of local dimensionality measures in benchmarking nearest neighbor search. Information Systems 101.
* Bajaj et al. (2016). MS MARCO. arXiv:1611.09268.
* Beyer, Goldstein, Ramakrishnan, Shaft (1999). When is "nearest neighbor" meaningful? ICDT.
* Charikar (2002). Similarity estimation techniques from rounding algorithms. STOC.
* Chen et al. (2024). RoarGraph: a projected bipartite graph for efficient cross modal approximate nearest neighbor search. VLDB.
* He, Kumar, Chang (2012). On the difficulty of nearest neighbor search. ICML.
* Indyk, Motwani (1998). Approximate nearest neighbors: towards removing the curse of dimensionality. STOC.
* Jaiswal et al. (2022). OOD DiskANN: efficient and scalable graph ANNS for out of distribution queries. arXiv:2211.12850.
* Lv, Josephson, Wang, Charikar, Li (2007). Multi probe LSH: efficient indexing for high dimensional similarity search. VLDB.
* Malkov, Yashunin (2018). Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs. IEEE TPAMI.
* Radovanović, Nanopoulos, Ivanović (2010). Hubs in space. JMLR 11.
* Suzuki, Hara, Shimbo, Saerens, Fukumizu (2013). Centering similarity measures to reduce hubs. EMNLP.
* Thakur et al. (2021). BEIR. NeurIPS Datasets and Benchmarks.
