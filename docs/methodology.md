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

## Diagnostics that explain failures

| Measure | Definition | Reference |
|---|---|---|
| Relative contrast | Mean distance from the query to the data divided by the distance to its nearest neighbor. Near 1 means the nearest neighbor is barely nearer than a random point | He, Kumar, Chang (2012) |
| Local intrinsic dimension | Maximum likelihood estimate from the query's k = 20 nearest distances | Levina and Bickel (2004); Amsaleg et al. (2015) |
| Hubness | Skew of how often each point appears in other points' neighbor lists | Radovanović et al. (2010) |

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
6. **Seeds and environment** are stored with every result (`results/*/summary.json`).

## Tests

`tests/test_sanity.py` checks the code against answers known from theory: exact search matches a
float64 computation, the SimHash collision rate matches 1 minus theta over pi, LSH with enough tables
reaches recall 1, the collision formula has the right limits, and the LID estimator recovers the
dimension of data with known intrinsic dimension.
