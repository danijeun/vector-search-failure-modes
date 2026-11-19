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

Seed 0 for every sample. 4.3% of ID queries have a near duplicate in the base (cosine above 0.95);
they are kept and reported.

## DBpedia with OpenAI embeddings (C1, real data)

* **Source:** [`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M`](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M),
  1M DBpedia entities, 3072 dimensions (also carries 1536 dimension ada 002 vectors). Apache 2.0.
* **Use:** OpenAI's v3 models are trained so that the first d values still form a usable embedding
  (Matryoshka training; the API exposes this as the `dimensions` parameter). Truncating and
  renormalizing gives a real dimension sweep from 3072 down to 64.
* **Status:** not downloaded yet (Week 2).

## Synthetic data

Gaussian data generated in code with a chosen intrinsic dimension embedded in a larger ambient
dimension through a random rotation, optional clusters, and queries shifted by a chosen amount.
Used to separate causes that real data mixes together. Every result averages at least 3 seeds.
