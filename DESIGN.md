# VectorForge design

## Architecture

VectorForge keeps vectors and indexes in memory. The C++17 core implements scoring and search, while Python exposes the API, CLI and web demo.

```text
Python API / CLI / web demo
           |
      pybind11 bindings
           |
       Shared Index
           |
   Flat / HNSW / IVF / IVF-PQ / LSH
```

The shared index manages IDs, metadata, deletion, filtering and persistence. Each search implementation manages its own index structures.

| Component | Source |
|---|---|
| Shared index and exact search | [index.hpp](include/vectorforge/index.hpp) |
| Distance kernels and SIMD dispatch | [distance.hpp](include/vectorforge/distance.hpp) |
| Graph search | [hnsw.hpp](include/vectorforge/hnsw.hpp) |
| Inverted lists and clustering | [ivf.hpp](include/vectorforge/ivf.hpp), [kmeans.hpp](include/vectorforge/kmeans.hpp) |
| Hash search | [lsh.hpp](include/vectorforge/lsh.hpp) |
| Python bindings and interface | [bindings.cpp](src/bindings.cpp), [vectorforge](vectorforge/) |

## Scoring and search

All indexes use lower-is-better scores. Squared L2 and Euclidean distance have the same mathematical ranking, though their returned values differ.

| Metric | Score |
|---|---|
| `l2` | Sum of squared coordinate differences |
| `euclidean` | Square root of squared L2 |
| `cosine` | `1 - cosine similarity` |
| `dot` | Negative dot product |

The implementation uses scalar kernels and AVX2/FMA kernels where supported by the build. A bounded max-heap retains the best K candidates.

- **Flat** scores every live vector and supplies the exact baseline.
- **HNSW** builds a layered proximity graph. Search descends through upper layers and uses a best-first search at the base layer. `M` controls connectivity, `ef_construction` controls construction breadth and `ef` controls query breadth.
- **IVF** trains centroids with k-means++ seeding and Lloyd iterations. A query selects `nprobe` centroids and scans their lists.
- **IVF-PQ** quantises residuals into subspace codes and scores them using lookup tables. Keeping raw vectors enables optional exact re-ranking.
- **LSH** hashes vectors into random-hyperplane buckets. Multi-probe search visits nearby buckets and scores the candidates.

## Storage and updates

External IDs are unique among live rows. Metadata filters combine equality terms with AND. Deletion marks rows as inactive, and `compact()` rebuilds from live raw vectors. HNSW may traverse deleted nodes to reach other nodes.

Searches share a read lock. Updates and compaction require an exclusive lock. Parallel HNSW construction uses striped locks. Index files use a versioned binary format with native byte order.

## Cost and limitations

Let `N` be the number of vectors, `D` their dimension, `K` the requested result count, `C` the number of IVF lists, `P` the number of probed lists and `S` the number of scanned candidates.

| Index | Query cost | Main storage |
|---|---|---|
| Flat | O(ND + N log K) | O(ND) |
| HNSW | Data dependent, based on visited nodes and edges | O(ND + NM) expected |
| IVF | O(CD + C log(P+1) + S(D + log K)) | O(ND + CD + N) |
| IVF-PQ | Centroid selection, lookup-table construction and O(S(m + log K)) scoring for m subquantisers | O(Nm + CD + 256D), plus O(ND) if raw vectors are kept |
| LSH | Hashing, bucket probes and candidate scoring, plus an O(N) visited array | O(ND + LN + LbD) for L tables and b bits |

These estimates omit metadata and container overhead. IVF and PQ training depend on the first inserted batch, so it should represent the data. Rebuilding requires raw vectors. Bulk updates block searches until they finish, and saving rewrites the index file. The LSH visited array and IVF-PQ lookup-table construction can add overhead at query time.

## SIFT1M methodology

The [SIFT1M dataset](https://github.com/erikbern/ann-benchmarks#data-sets) contains 1,000,000 128-dimensional image descriptors, 10,000 held-out queries and published neighbours. The dataset hash and machine details are recorded in the [L2 metadata](results/sift/metadata.json) and [Euclidean metadata](results/sift_euclidean/metadata.json).

1. Use the first 1,000, 10,000, 100,000 and 1,000,000 database vectors. Sample 200 held-out queries without replacement using seed 42.
2. Run squared L2 and Euclidean separately. Compute exact Top-10 IDs with Flat for each size. At one million vectors, distances matched the published neighbours after taking the square root for squared L2. Published ID overlap can differ slightly because of ties.
3. Request four build workers and use index seed 42. Parallel HNSW construction can vary between runs. LSH construction is serial.
4. Warm up with five queries, then time three passes of individual Python search calls on one query thread. Recall uses the first pass.

The reported settings use HNSW with `M=16` and `ef_construction=200`, IVF with up to 256 lists, IVF-PQ with 16 subquantisers and no raw vectors, and LSH with 16 tables and 12 bits. The CSV files include the query parameter sweeps.

Recall@10 is the mean of `|Exact Top-10 ∩ Retrieved Top-10| / 10` across queries. Speed-up is Flat mean latency divided by index mean latency at the same size and metric. Memory is an index estimate in decimal MB and excludes allocator overhead, temporary buffers and other process memory.

The recorded machine used Windows 11, an AMD Ryzen 5 7520U, 16 GB RAM, Python 3.12.6, NumPy 2.5.5 and h5py 3.16.0. The runs used different extension builds, as reflected in their metadata, so timing differences also include build and system variation.

## Results and validation

The [README](README.md#sift1m-benchmark-results) summarises the one-million-vector results. The [L2 CSV](results/sift/results.csv) and [Euclidean CSV](results/sift_euclidean/results.csv) contain all sizes, parameter sweeps and p95 latency. The [L2 scaling plot](results/sift/scaling.png) and [Euclidean scaling plot](results/sift_euclidean/scaling.png) show changes with dataset size.

The [L2 memory plot](results/sift/memory_tradeoffs.png) and [Euclidean memory plot](results/sift_euclidean/memory_tradeoffs.png) use the recorded index estimates. The recall and latency panels use one fixed query setting per index at the largest recorded size. Query settings do not change the stored index size.

HNSW achieved low query latency at the cost of a longer build. IVF-PQ reduced estimated memory with lower recall in the recorded configuration. SIFT1M measures image-descriptor retrieval, so text embeddings may have different trade-offs.

The [build-parameter sweep](results/sift_build_sweep/analysis.md) varies HNSW `M`, IVF `nlist`, PQ `m` and LSH `bits` at 100K and 1M vectors. Query settings stay fixed per index, so the results show the effect of changing construction settings without matching recall. The [1M plot](results/sift_build_sweep/build_sweep_1000000.png) and [CSV](results/sift_build_sweep/results.csv) include build time and estimated memory alongside retrieval quality and latency.

The recorded full test run passed 55 tests, including SIFT integration tests for distances, exact search, approximate indexes and persistence. Run `python -m pytest -q` after the [Windows setup](README.md#installation-on-windows).
