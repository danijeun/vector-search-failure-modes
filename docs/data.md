# Data card

## MS MARCO with Cohere embeddings (main set)

* **Source:** [`Cohere/beir-embed-english-v3`](https://huggingface.co/datasets/Cohere/beir-embed-english-v3), folder `msmarco/`.
  Passages from MS MARCO (Bajaj et al., 2016) embedded by Cohere with `embed-english-v3.0`,
  released alongside the BEIR benchmark (Thakur et al., 2021).
* **Files used:** `corpus/0000.parquet` (first 1,000,000 passages, 2.1 GB), `queries/dev.parquet`
  (6,980 dev queries), `qrels/dev.parquet`. SHA256 sums are in `scripts/download_data.py`.
* **Vectors:** 1024 float32 values, unit length, so inner product, cosine similarity and Euclidean
  distance give the same neighbor ranking.
* **License:** MS MARCO is provided by Microsoft for non commercial research only. We never
  redistribute it; `make data` downloads it from the original source.

### Sampling (Week 1)

`knnfail.data.load_msmarco(n_base, n_queries, seed)` reads the corpus one row group at a time
(100 groups of 10,000 rows) and keeps a uniform random sample, so memory stays low.

* **Base:** 200,000 passages, the vectors that get indexed.
* **ID queries (in distribution):** 1,000 further passages from the same sample that are not in the
  base. They were embedded in document mode, exactly like the base.
* **OOD queries (out of distribution):** 1,000 real Bing user questions sampled from the dev set,
  embedded in query mode by the same model. Same model and topics, but a different kind of text and
  encoder mode. This is what a deployed RAG system receives.

For the Week 3 query bridges (mitigation M3) the other 5,980 dev questions, never used as test
queries, form the pool of past user questions; `Split.q_ood_rows` records which rows were tested.

For the size condition C3 (Week 4) each seed draws one 200,000 passage sample and the smaller
bases (12,500 to 100,000) are its prefixes, so the bases are nested and only n changes. The same
1,000 ID and 1,000 OOD queries are used at every size.

Seed 0 for every sample. 4.3% of ID queries have a near duplicate in the base (cosine above 0.95);
they are kept and reported.

## DBpedia with OpenAI embeddings (C1, real data)

* **Source:** [`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M`](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M),
  1M DBpedia entities, 3072 dimensions (also carries 1536 dimension ada 002 vectors). Apache 2.0.
* **Use:** OpenAI's v3 models are trained so that the first d values still form a usable embedding
  (Matryoshka training; the API exposes this as the `dimensions` parameter). Truncating and
  renormalizing gives a real dimension sweep from 3072 down to 64.
* **Files used:** the first 7 of 63 parquet files (about 110,000 entities, 2.8 GB), checked by SHA256.
* **Sampling:** 100,000 base vectors and 1,000 queries, seed 0, truncated to 64, 128, 256, 512,
  1024, 2048 and 3072 dimensions and renormalized.

## Synthetic data

Generated in code (`src/knnfail/synthetic.py`), 100,000 points and 500 queries per setting, 3 seeds:

* **Gaussian:** isotropic data on the unit sphere, so intrinsic dimension equals ambient dimension.
* **Curved manifold:** m dimensional Gaussian codes z mapped to D dimensions by `tanh(A z + b)`, then
  normalized. The map is nonlinear on purpose: a linear map would only be a rotation, which every
  method handles trivially. A unit test checks that the measured LID matches m.
* **Clusters:** 100 Gaussian clusters in 128 dimensions (sigma 1.0), chosen so ordinary queries match
  MS MARCO (nearest neighbor similarity about 0.65, relative contrast about 1.7). Shifted queries move
  ordinary queries by s along one fixed direction (like query mode embeddings sitting apart from
  documents); between cluster queries blend points from two different clusters.

Used to separate causes that real data mixes together.
