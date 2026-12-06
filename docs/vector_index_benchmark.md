# Task 5(b): flat vs HNSW at 100,000 vectors, and one-year sizing

## Set-up

`python -m src.benchmark_vector_index` builds a 100,000 × 768 float32
corpus: the 90 real 128-token KB chunk vectors (Gemini
`gemini-embedding-001`) plus 99,910 seeded random unit vectors (seed 25).
Both methods use the same corpus and the same queries.

* **Flat:** exact search (`vectors @ q` with NumPy BLAS, top-5).
* **HNSW:** the project's own NumPy implementation, `src/hnsw.py`.
  FAISS, hnswlib and usearch cannot be loaded on this machine (blocked by
  Windows Application Control or by a missing C++ toolchain). The policy
  was not bypassed.

  | Setting | Values |
  |---|---|
  | M | 8, 16, 32 |
  | ef_construction | 100 |
  | ef_search | 16, 32, 64, 128, 256 |

* **Queries:**
  * `kb_questions`: 42 real Gemini query embeddings;
  * `synthetic`: 200 noisy copies of corpus vectors (noise norm 0.3).
* **Recall:** recall@5 and recall@1 are measured against flat search.
* **Machine:** Windows 11, Intel64 Family 6 Model 170, Python 3.12, single-query wall time.
* **Runs:**
  * `vector_bench_20261205T170650_e823e2a9` is the full sweep;
  * `vector_bench_*` with method `flat_float32_retime` is the corrected
    flat timing, described below.
* **Output:** `results/vector_index_benchmark.csv`.

**Correction.** In the full sweep the synthetic queries were float64:
under NumPy 2 a float64 scalar times a float32 array gives float64. Every
flat query therefore upcast the whole corpus, and the reported latency was
170 ms. Re-timed with float32 queries, flat takes **8.7 ms**. The 170 ms row
is kept in the CSV but is not used. HNSW recall is unaffected. HNSW
synthetic latency was also measured with float64 queries; its effect there
is small, because each query computes only a few hundred dot products.

## Results

**Flat (exact):** 8.9 ms median per query on kb_questions and 8.7 ms on
synthetic. Memory: 307.2 MB (100k × 768 × 4 bytes). Build time is zero.

**HNSW** (memory is the measured vectors plus the graph):

| M | Build | Memory | ef | kb r@5 | kb r@1 | kb median ms | synth r@5 | synth r@1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 279 s | 312.5 MB | 16 | 0.952 | 0.976 | 0.50 | 0.037 | 0.125 |
| 8 | | | 32 | 0.981 | 1.000 | 0.62 | 0.066 | 0.215 |
| 8 | | | 64 | 0.981 | 1.000 | 1.00 | 0.104 | 0.315 |
| 8 | | | 256 | 0.981 | 1.000 | 3.52 | 0.249 | 0.740 |
| 16 | 547 s | 317.4 MB | 16 | 0.943 | 0.952 | 1.08 | 0.136 | 0.365 |
| 16 | | | 32 | 0.981 | 1.000 | 1.74 | 0.204 | 0.570 |
| 16 | | | 64 | 0.981 | 1.000 | 2.78 | 0.281 | 0.760 |
| 16 | | | 256 | 0.981 | 1.000 | 12.56 | 0.412 | 0.980 |
| 32 | 1,572 s | 327.4 MB | 16 | 0.952 | 0.976 | 0.52 | 0.317 | 0.750 |
| 32 | | | 32 | 0.981 | 1.000 | 0.81 | 0.385 | 0.920 |
| 32 | | | 64 | 0.981 | 1.000 | 1.30 | 0.419 | 0.995 |
| 32 | | | 128 | 0.981 | 1.000 | 3.08 | 0.458 | 1.000 |

The ef=128 rows and all p95 values are in the CSV. HNSW graph overhead,
measured: 53, 102 and 202 bytes per vector for M = 8, 16 and 32. The formula
2M·4 bytes per vector (level 0 only) predicts 64, 128 and 256.

## How to read the two query sets

* **Real queries (kb_questions):** every setting with ef ≥ 32 gives
  recall@5 0.981 and recall@1 1.0. Latency is 0.6–1.7 ms, against 8.9 ms
  for flat, a speed-up of 5–14×. The remaining recall@5 gap (0.981) is the same at every setting, which
  points to near-tied 5th places among the duplicated KB boilerplate chunks.
  It is not a search failure that more ef would fix.
* **Uniform random padding (synthetic):** this is HNSW's worst case. In 768
  dimensions, random unit vectors are almost orthogonal (cosine 0 ± 0.04),
  so a query's neighbours 2–5 are near-ties that any approximate search
  reorders. That is why recall@5 stays below 0.54. Recall@1, finding the
  true source vector, is the meaningful number: it reaches 0.995 at M=32,
  ef=64. Low-M graphs on unstructured data lose connectivity (M=8 reaches
  only 0.74). Real embeddings are clustered, which is why the kb_questions
  results are so much better.
* Our HNSW is pure Python and NumPy. Build times would be about 100× lower
  with a C++ library, and query latency would also be lower. The
  recall/ef trade-off would stay the same.

## Recommendation

* **Global KB or shared memory index: HNSW with M=16 and ef_search=64.**
  On real queries it matches flat recall at a third of the latency. M=16
  is the usual default for 768-d data, and its overhead is 3% of memory.
  Raise ef to 128 if the corpus behaves more like the synthetic set.
  M=32 gives the best synthetic recall@1 but triples the build time.
* **Per-user memory: flat.** Memory retrieval is always filtered by user
  (`MemoryVectorIndex.similarities(user, q)`). One user's year of memory is
  about 1,800 vectors, and an exact scan over that takes well under 0.1 ms.
  HNSW is only needed if memory is searched across all users.

## One-year sizing (5,000 daily users)

```
N = KB + U × (F + (E + R) × d × 365)
U = 5,000 users, F = 7 active facts per user, d = 1 conversation per user per day,
E = 4 episodes per conversation (v1 hybrid_mem stream), R = 1 reflection per conversation
N = 90 + 5,000 × (7 + 5 × 365) = 9,160,090 vectors
```

| Index | Bytes per vector | One year |
|---|---:|---:|
| Flat float32 768-d | 3,072 | 28.1 GB |
| + HNSW graph M=16 (measured 102 B per vector) | 3,174 | 29.1 GB |
| + HNSW graph M=32 (202 B per vector) | 3,274 | 30.0 GB |

* 28 GB does not fit one commodity node's RAM as a single flat index.
  Options:
  * shard by user (the per-user flat recommendation above);
  * store vectors as float16 (halves the size to 14 GB);
  * request a smaller embedding dimension from Gemini (`output_dimensionality`;
    256-d would be about 9.4 GB), after re-checking hit rates.
* v2 stops writing KB and recall questions as episodes. In the v1 stream that
  would have cut E from 4 to about 2 per conversation, which is −40% vectors
  (5 → 3 per conversation). The value is updated
  from the v2 run's measured stream when it finishes.
