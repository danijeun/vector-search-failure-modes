# Decision log

| Date | Decision | Reason |
|---|---|---|
| Nov 15, 2026 | Study all three algorithms (exact kNN, LSH, HNSW) | Each rests on a different assumption, so each should fail in its own way |
| Nov 15, 2026 | Failure conditions C1 (dimension) and C2 (query shift); C3 (size) only if time allows | Four weeks for two people |
| Nov 15, 2026 | Main data: MS MARCO with Cohere `embed-english-v3.0` | Commercial embeddings, real Bing queries from the same model give a real query shift, used by VectorDBBench |
| Nov 15, 2026 | DBpedia with OpenAI `text-embedding-3-large` for real C1 | Matryoshka truncation is a real practice for cutting storage cost and gives a clean dimension sweep |
| Nov 15, 2026 | Rejected LAION, Yandex Text to Image, Quora, SIFT and GIST | Data availability issues, older models, no real query shift, or not modern embeddings |
| Nov 15, 2026 | Write our own LSH | `faiss.IndexLSH` scans every binary code, so it cannot show bucket behavior |
| Nov 15, 2026 | Sample 200,000 passages | WSL sees about 7.8 GB of RAM |
| Nov 15, 2026 | Widen the LSH sweep to K from 4 to 12 and L up to 256 | The first grid (K from 12 to 20, L up to 64) never reached high recall, which would have been an unfair comparison |
| Nov 15, 2026 | Judge LSH by fraction of vectors compared | Our LSH is plain Python, so its wall clock time is not comparable with compiled libraries |
