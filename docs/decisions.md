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
| Nov 19, 2026 | Synthetic manifold built as `tanh(A z + b)`, then normalized | A linear map of m Gaussian dimensions is only a rotation, which every method handles trivially; the nonlinear map keeps intrinsic dimension m at any ambient dimension (unit test checks measured LID) |
| Nov 19, 2026 | Dropped d = 2 from the Gaussian sweep | Points on the unit circle produce float32 ties, giving a meaningless LID of 0.1 and contrast of 10^12 |
| Nov 19, 2026 | Cluster data: 100 clusters, d = 128, sigma 1.0 | Chosen so in distribution queries match MS MARCO (nearest neighbor similarity about 0.65, relative contrast about 1.7) |
| Nov 19, 2026 | LSH cost for recall 0.9 interpolated on a log cost scale | The (K, L) grid is coarse, so the raw minimum jumps in steps; interpolation along L for each K gives a smooth, comparable number |
| Nov 19, 2026 | LSH evaluated through the first table where each point collides with the query | Gives recall and cost for every L from one pass; a unit test checks it equals the normal search |
| Nov 19, 2026 | Week 2 results come from the code in the Week 2 code commit | The runs started before that code was committed, so the environment files record `6fa30f4+dirty`; the code was not changed afterwards |
| Nov 25, 2026 | Week 2 report stored with grammar fixes | Typos and the generative AI sentence were corrected after submission; numbers, figures and layout are unchanged |
| Nov 19, 2026 | Three seeds for synthetic and MS MARCO runs, one for DBpedia | DBpedia loads 3072 dimension vectors and is the slowest; seed spread elsewhere was small |
| Nov 26, 2026 | Explain LSH cost with the LSH exponent rho, regenerating every Week 2 setting from its seed | rho is the quantity LSH theory says sets the cost, so it explains rather than only correlates; regenerating avoids storing the data |
| Nov 26, 2026 | Rebuild the HNSW graph in FAISS (same M = 16, efConstruction 200) for the mechanism study | FAISS exposes the links and counts distance computations per query; `hnswlib` does not |
| Nov 27, 2026 | Query bridges inserted with `hnswlib` `mark_deleted` | Deleted nodes are still walked but never returned, so the bridges change only the search path; a unit test checks this |
| Nov 27, 2026 | Bridge pool = the 5,980 dev questions not used as test queries, with an equal number of extra passages as control | Keeps test queries out of the index; the control separates "more nodes" from "nodes where queries land" |
| Nov 28, 2026 | Timed Week 3 runs one at a time | Running the mechanism study and M2 together ran out of memory (WSL sees about 7.8 GB) |
| Nov 29, 2026 | Week 3 results come from the code in the Week 3 code commit | The runs used that code before it was committed, so the environment files record `994fec7+dirty`; the code was not changed afterwards |
| Dec 2, 2026 | Week 3 report stored exactly as submitted | No edits after submission |
| Dec 3, 2026 | C3 run on nested MS MARCO samples from 12,500 to 200,000, not 400,000 | Loading 400,000 vectors peaks near 5 GB of the 7.8 GB WSL sees |
| Dec 3, 2026 | Own HNSW search over the FAISS graph | Needed to force the start point and record every evaluated node; FAISS only returns counts |
| Dec 3, 2026 | Week 3 hub explanation for DBpedia at 64 dims rejected | Centering lowered hubness skew from 2.05 to 1.81 but recall stayed at 0.81 to 0.80; links among the true neighbors explain it instead |
| Dec 3, 2026 | Week 4 results come from the code in the Week 4 code commit | Same as Weeks 2 and 3: the environment files record `65ac11d+dirty` |
| Dec 7, 2026 | Repository trimmed for the final version | Weekly deliverables moved to `reports/`; console logs and the citation file removed (the CSVs hold every number) |
