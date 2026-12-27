# VectorForge design

VectorForge is an in-memory vector search engine with a C++17 implementation and a Python
interface. It provides an exact baseline and four approximate index variants. The project
also includes a CLI, a document-search demo and SIFT1M benchmarks.

## Architecture

```text
Python API / CLI / web demo
            |
         pybind11
            |
         Index
     +------+-------+--------+
     |      |       |        |
   Flat   HNSW     IVF      LSH
                    |
                  IVF-PQ
```

The shared `Index` layer manages IDs, vector storage, metadata, deletion, filtering and
persistence. Index implementations supply the insertion and search logic and serialise their
own structures. The Python bindings release the GIL during bulk insertion and search.

| Component | Location |
|---|---|
| Shared storage and exact search | [index.hpp](include/vectorforge/index.hpp) |
| Distance kernels and SIMD dispatch | [distance.hpp](include/vectorforge/distance.hpp) |
| Graph search | [hnsw.hpp](include/vectorforge/hnsw.hpp) |
| Inverted lists and quantisation | [ivf.hpp](include/vectorforge/ivf.hpp), [kmeans.hpp](include/vectorforge/kmeans.hpp) |
| Hash-based search | [lsh.hpp](include/vectorforge/lsh.hpp) |
| Index creation and persistence | [vectorforge.hpp](include/vectorforge/vectorforge.hpp) |
| Python bindings | [bindings.cpp](src/bindings.cpp) |
| API and CLI | [vectorforge/](vectorforge/) |

## Distance and ranking

All indexes use a lower-is-better internal score.

| Metric | Score | Notes |
|---|---|---|
| L2 | Squared Euclidean distance | Preserves Euclidean ranking without a square root |
| Cosine | `1 - cosine` | Vectors and queries are normalised before scoring |
| Dot | Negative dot product | Larger dot products rank first |

The implementation includes scalar distance kernels and AVX2/FMA kernels where the build
supports them. A bounded max-heap maintains the best K candidates. Ties are ordered by
internal row number.

## Index algorithms

### Flat

Flat scans every live vector and computes its score. It supplies the exact Top-K baseline
for the benchmarks. Query cost grows with the number and dimensionality of vectors.

### HNSW

HNSW builds a layered proximity graph. Each node receives a randomly sampled level. Search
descends greedily through the upper layers and uses best-first traversal at layer 0.
Neighbour selection can use a diversity heuristic. `M` controls graph connectivity,
`ef_construction` controls construction search breadth, and `ef` controls query breadth.
Parallel insertion can change the resulting graph between runs.

### IVF and IVF-PQ

IVF trains centroids using k-means++ seeding and Lloyd iterations. Each vector is assigned
to a list. A query ranks the centroids and scans the `nprobe` selected lists. The default
list count is based on the size of the first inserted batch.

IVF-PQ splits residual vectors into subspaces and stores a code per subspace. Queries score
codes using lookup tables. With `keep_raw=1`, optional re-ranking can score candidates using
their original vectors. With `keep_raw=0`, the index retains codes and codebooks without
the original vectors.

### LSH

LSH hashes vectors with random hyperplanes centred on the first batch's mean. Multi-probe
search visits the home bucket and buckets obtained by flipping low-margin bits. Candidate
vectors are scored with the configured distance metric.

## Storage and operations

- **IDs and metadata.** External IDs are unique among live rows. Equality filters combine
  metadata terms with AND. A selective posting list can be scanned exactly when raw vectors
  are available and its size is below the configured `prefilter` threshold.
- **Deletion.** Deleted rows are marked as tombstones. HNSW can still traverse them to reach
  other nodes. IVF removes the row from its list. `compact()` rebuilds from live raw vectors.
- **Concurrency.** Searches share a read lock. Updates and compaction take an exclusive
  lock. HNSW uses striped locks while building in parallel.
- **Persistence.** Indexes use a versioned binary format. Saves write to a temporary file
  before renaming it. The format uses native byte order.

## Complexity

Let `N` be the number of rows, `D` the vector dimension, `K` the result count, `C` the number
of IVF lists and `P` the number probed. `S` denotes scanned candidates, `V` distance evaluations,
`E` examined graph edges, `L` hash tables, `b` hash bits and `m` PQ subquantisers.

| Index | Query cost | Main storage |
|---|---|---|
| Flat | O(ND + N log K) | O(ND) |
| HNSW | O(VD + E + V log V), data dependent | O(ND + NM) expected |
| IVF | O(CD + C log(P+1) + S(D + log K)) | O(ND + CD + N) |
| IVF-PQ | O(CD + C log(P+1) + P·256D + S(m + log K)) for L2 | O(Nm + CD + 256D), plus O(ND) if raw vectors are kept |
| LSH | O(N + LbD + Lb log b + candidate scoring) | O(ND + LN + LbD) |

These estimates omit metadata and container overhead. HNSW traversal depends on graph quality
and search settings. IVF construction includes centroid training and assignment. IVF-PQ adds
codebook training and encoding. LSH currently allocates an N-sized visited array per query.

Flat construction copies O(ND) values. HNSW construction depends on the number of graph
nodes and edges visited during insertion. For IVF, assigning vectors costs O(NCD); training
with `T` sampled vectors and `I` Lloyd iterations costs approximately O((I+1)TCD).
IVF-PQ adds subspace codebook training and up to O(256ND) work to encode the vectors.
LSH hashes each vector into `L` tables in O(NLbD) time.

## SIFT1M experiment

### Dataset and environment

The [ANN-Benchmarks SIFT1M dataset](https://github.com/erikbern/ann-benchmarks#data-sets) contains
1,000,000 128-dimensional image descriptors, 10,000 held-out queries and published Top-100
neighbours. The [HDF5 download](https://ann-benchmarks.com/sift-128-euclidean.hdf5) is stored
under `data/sift/` locally. Its SHA-256 for the recorded run is
`dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`.

The recorded run used Windows 11, an AMD Ryzen 5 7520U with four physical cores and eight
logical processors, and 16 GB RAM. Python 3.12.6, NumPy 2.5.5 and h5py 3.16.0 were used.
The exact C++ compiler version for the installed extension was not recorded. The extension
hash and environment details are in [metadata.json](results/sift/metadata.json).

### Method

1. Use the first 1K, 10K, 100K and 1M database vectors. Select 200 held-out queries without
   replacement with seed 42. All indexes and sizes use the same queries.
2. Search with squared L2 and K=10. Compute exact Top-10 IDs with Flat for each size.
   At 1M, the square roots of the exact distances matched the published distances for all
   200 queries. Flat IDs had 0.9995 mean overlap with the published IDs because of ties.
3. Request four build workers and use index seed 42. HNSW's parallel construction can vary
   between runs. LSH construction is serial.
4. Warm up with five queries, then time three passes of individual Python search calls using
   one query thread. Recall uses the first pass. Report mean and p95 latency, build wall time,
   speed-up relative to Flat and estimated index memory.

Recall@10 is the mean fraction of exact Top-10 IDs returned by the index. The memory estimate
is in decimal MB and excludes allocator overhead, temporary buffers and other process memory.

### Results

| Vectors | Index and setting | Recall@10 | Mean ms | p95 ms | Speed-up | Build s | Est. MB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100,000 | Flat | 1.0000 | 3.3981 | 3.7548 | 1.00x | 0.160 | 52.1 |
| 100,000 | HNSW, ef=80 | 0.9960 | 0.2010 | 0.2541 | 16.90x | 10.978 | 68.3 |
| 100,000 | IVF, nprobe=16 | 0.9625 | 0.8300 | 1.1003 | 4.09x | 0.872 | 53.0 |
| 100,000 | IVF-PQ, nprobe=16 | 0.6095 | 0.3901 | 0.4182 | 8.71x | 2.713 | 3.6 |
| 100,000 | LSH, probes=8 | 0.9670 | 1.6139 | 2.5084 | 2.11x | 1.142 | 60.5 |
| 1,000,000 | Flat | 1.0000 | 31.8554 | 33.9352 | 1.00x | 1.761 | 521.0 |
| 1,000,000 | HNSW, ef=80 | 0.9825 | 0.3217 | 0.4047 | 99.02x | 203.507 | 682.5 |
| 1,000,000 | IVF, nprobe=16 | 0.9785 | 9.8891 | 12.3307 | 3.22x | 3.473 | 529.1 |
| 1,000,000 | IVF-PQ, nprobe=16 | 0.5395 | 1.1066 | 1.3704 | 28.79x | 9.925 | 33.3 |
| 1,000,000 | LSH, probes=8 | 0.9885 | 23.8139 | 37.8387 | 1.34x | 11.630 | 587.2 |

HNSW uses `M=16` and `ef_construction=200`. IVF uses `min(256, floor(sqrt(N)))` lists.
IVF-PQ uses 16 subquantisers with raw vectors disabled. LSH uses 16 tables and 12 bits.
On this sample, HNSW had the lowest latency among the high-recall settings shown and the
longest build time. IVF-PQ used less estimated index memory with lower recall.

The [CSV](results/sift/results.csv) contains all sizes and parameter sweeps. See the
[recall/latency plot](results/sift/recall_latency.png) and [scaling plot](results/sift/scaling.png).
Setup and reproduction commands are in [README.md](README.md#sift1m-benchmark-results).

## Validation

The recorded full test run passed 41 tests, including six SIFT integration tests. The suite
checks exact scoring, index behaviour, filtering, persistence and SIFT distances against the
published neighbours. Run `python -m pytest -q` after following the README setup.

## Limitations

- The engine runs in memory on one machine. Saving rewrites the index file.
- Bulk insertion blocks searches until the write completes.
- IVF centroids and PQ codebooks are trained on the first batch. Use a representative batch.
  `compact()` retrains from live vectors and requires raw vectors to be retained.
- Filters support equality terms joined by AND. The prefilter threshold does not adapt to N.
- IVF-PQ builds distance tables per probed list for L2 queries.
- The LSH visited array takes O(N) space per query.
- Index files use native byte order. The graph visualisation displays two-dimensional points.
- SIFT1M measures image-descriptor retrieval. Text embeddings may have different trade-offs.
