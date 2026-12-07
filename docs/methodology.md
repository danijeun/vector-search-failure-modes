# Methodology

## Task

k nearest neighbor search with k = 10 under cosine similarity on unit vectors.

## Metrics

| Metric | Definition | Why |
|---|---|---|
| Recall@10 | Share of the true 10 neighbors that the method returns | Main quality measure |
| 5th percentile recall | Recall of the hardest 5% of queries | Averages hide queries that fail badly |
| Share of queries with recall below 0.5 | Count of clear failures | Same reason |
| Queries per second | One CPU thread | Fair speed comparison |
| Build time, index memory | Build on all cores, memory on top of the raw vectors | Cost of each index |
| ef needed for recall 0.9 | Smallest HNSW ef that reaches mean recall 0.9, interpolated on log ef over the sweep 10 to 512 | One number for how hard HNSW must work |
| LSH cost for recall 0.9 | Smallest fraction of the data compared that reaches recall 0.9 over the (K, L) grid, interpolated along L on a log cost scale | LSH speed independent of our Python implementation |
| Tree speedup | KD or Ball tree query time against a brute force scan written the same way (Euclidean, NumPy, one thread) | Below 1 means the tree is slower than a plain scan |

## Diagnostics that explain failures

| Measure | Definition | Reference |
|---|---|---|
| Relative contrast | Mean distance from the query to the data divided by the distance to its nearest neighbor. Near 1 means the nearest neighbor is barely nearer than a random point | He, Kumar, Chang (2012) |
| Local intrinsic dimension | Maximum likelihood estimate from the query's k = 20 nearest distances | Levina and Bickel (2004); Amsaleg et al. (2015) |
| Hubness | Skew of how often each point appears in other points' neighbor lists | Radovanović et al. (2010) |
| LSH exponent rho (Week 3) | ln(1 minus theta_10/pi) over ln(1 minus theta_random/pi), with theta_10 the angle to the 10th neighbor and theta_random the median angle to random points. LSH theory says the best LSH compares about n^rho points | He, Kumar, Chang (2012); Indyk and Motwani (1998) |
| Neighbor hubness N10 (Week 3) | For each query, how often its true neighbors appear among the 10 nearest neighbors of other base points; low means anti hubs, hard for a greedy walk to reach | Radovanović et al. (2010) |
| HNSW search work (Week 3) | Distance computations per query in the same graph rebuilt in FAISS | |
| Links among the true neighbors (Week 4) | Number of level 0 graph links (directed) among a query's 10 true neighbors; few links mean the neighbors are scattered across regions of the graph | |
| Start point test (Week 4) | Recall when level 0 search starts at the query's true nearest neighbor or at a random node, compared with the normal upper level descent | |

## Fairness rules

1. **Ground truth** is computed by brute force and checked against FAISS `IndexFlatIP`.
2. **No single setting comparisons.** HNSW is swept over ef and LSH over bits per table K and
   number of tables L. Methods are compared on their full recall vs speed curves, as in ANN
   Benchmarks. A failure counts only if it holds at every tuned setting.
3. **One thread** for all search timing; BLAS is limited with `threadpoolctl` and `hnswlib` is set
   to one thread. Index builds use all cores and are reported separately.
4. **Warm up** queries are run before timing HNSW.
5. **Our LSH runs in Python**, so its cost is judged by the fraction of vectors compared, not by
   wall clock speed, and its recall is checked against the formula
   1 minus (1 minus (1 minus theta over pi) to the K) to the L.
6. **Seeds and environment** are stored with every result (`results/week1/summary.json`,
   `results/week*/*_env.json`).
7. **One evaluation for every setting.** All Week 2 experiments call `knnfail.bench.evaluate`, so each
   point on every curve is measured the same way. LSH recall and cost for every L come from one pass
   that records the first table where each point collides with the query; a unit test checks it
   gives the same result as a normal search.
8. **Mitigations are compared against the original on the same curve and with their cost**
   (Week 3): recall vs queries per second at equal search budgets, plus index memory and build time.
   Multiprobe LSH uses the same first hit evaluation per number of probes; query bridges are
   compared against the same number of extra passages.
9. **Our own HNSW search for inspection** (Week 4). `knnfail.graph.HNSWGraph` copies the links of a
   FAISS HNSW graph and repeats the standard search (greedy on upper levels, beam of ef on level 0),
   so the start point can be forced and every evaluated node recorded. A unit test checks it
   returns the same neighbors as FAISS. Hubness reduction is tested by centering (subtract the base
   mean, renormalize), with the top ef candidates reranked by the original cosine.

## Tests

`tests/test_sanity.py` checks the code against answers known from theory: exact search matches a
float64 computation, the SimHash collision rate matches 1 minus theta over pi, LSH with enough tables
reaches recall 1, the collision formula has the right limits, the LID estimator recovers the
dimension of data with known intrinsic dimension, the synthetic manifold has the intrinsic dimension
it was built with, the fast LSH evaluation matches a normal search, and the batched hash keys match
the per table keys, multiprobe with one probe equals plain LSH and more probes only add candidates,
HNSW bridge nodes are walked but never returned, and our HNSW search matches FAISS. The run environment record is tested too.
