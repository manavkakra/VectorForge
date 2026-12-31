# SIFT1M build-parameter experiments

## Method

The sweep uses Euclidean distance on the first 100,000 and 1,000,000 SIFT vectors. It samples 200 held-out queries without replacement with seed 42. Flat supplies exact Top-10 IDs for each size. Each configuration is built once, with four build workers requested and index seed 42. LSH construction is serial.

After five warm-up queries, three passes time individual Python search calls on one query thread. Recall@10 uses the first pass. Speed-up in the [CSV](results.csv) is relative to the Flat mean latency at the same size. Memory is VectorForge's estimated index size in decimal MB, excluding allocator overhead and temporary buffers.

Each index varies one build parameter while holding its query setting fixed. The [metadata](metadata.json) records the dataset and extension hashes, query IDs and software environment. CPU model and RAM were unavailable in this run's environment metadata.

## One-million-vector results

| Index | Build parameter | Query setting | Recall@10 | Mean ms | Build s | Est. MB |
|---|---|---|---:|---:|---:|---:|
| Flat | — | Exact | 1.0000 | 44.425 | 2.483 | 521.000 |
| HNSW | M=8 | ef=80 | 0.9230 | 0.306 | 189.426 | 619.135 |
| HNSW | M=16 | ef=80 | 0.9825 | 0.412 | 260.999 | 682.522 |
| HNSW | M=32 | ef=80 | 0.9925 | 0.583 | 318.708 | 810.244 |
| IVF | nlist=128 | nprobe=16 | 0.9955 | 21.140 | 3.703 | 529.066 |
| IVF | nlist=256 | nprobe=16 | 0.9785 | 12.814 | 5.148 | 529.131 |
| IVF | nlist=512 | nprobe=16 | 0.9570 | 7.384 | 9.728 | 529.262 |
| IVF-PQ | m=8 | nprobe=16 | 0.3380 | 1.457 | 12.089 | 25.262 |
| IVF-PQ | m=16 | nprobe=16 | 0.5395 | 2.175 | 18.033 | 33.262 |
| IVF-PQ | m=32 | nprobe=16 | 0.7005 | 4.440 | 34.734 | 49.262 |
| LSH | bits=8 | probes=8 | 1.0000 | 81.624 | 11.681 | 585.197 |
| LSH | bits=12 | probes=8 | 0.9885 | 27.077 | 18.763 | 587.190 |
| LSH | bits=16 | probes=8 | 0.9150 | 7.894 | 25.405 | 608.659 |

See the [100K plots](build_sweep_100000.png) and [1M plots](build_sweep_1000000.png) for all four metrics. The CSV also includes p95 latency and speed-up.

## Interpretation

### HNSW

Increasing `M` adds graph connectivity. At 1M, recall rose from 0.9230 at M=8 to 0.9825 at M=16, then to 0.9925 at M=32. The last step added about 58 seconds of construction and 128 MB of estimated memory, while mean latency rose from 0.412 to 0.583 ms. At 100K, M=16 and M=32 reached 0.9960 and 0.9965 recall. M=16 is a useful starting point for this workload, with M=32 worth testing when the extra recall matters.

### IVF

With `nprobe=16`, increasing `nlist` selects a smaller fraction of the coarse lists. At 1M, moving from 128 to 512 lists reduced latency from 21.140 to 7.384 ms and recall from 0.9955 to 0.9570. More centroids increased build time from 3.703 to 9.728 seconds. The actual number of scanned vectors depends on list balance. Tune `nprobe` alongside `nlist` for a target recall.

### IVF-PQ

Increasing `m` divides the 128 dimensions into more subspaces and stores more code bytes per vector. With raw vectors disabled, recall rose from 0.3380 at m=8 to 0.7005 at m=32. Estimated memory rose from 25.262 to 49.262 MB, and latency from 1.457 to 4.440 ms. Quantisation and the limited set of probed lists both constrain recall. Exact re-ranking would require retaining raw vectors and was not measured here.

### LSH

More hash bits produce more specific buckets. At 1M, bits=8 returned 1.0000 recall but took 81.624 ms, slower than Flat's 44.425 ms. Bits=16 reduced latency to 7.894 ms at 0.9150 recall. Bits=12 achieved 0.9885 recall at 27.077 ms. These results are consistent with fewer candidates in narrower buckets; candidate counts were not instrumented.

## Limits

These are single builds per configuration, not confidence intervals. Parallel HNSW construction can vary between runs. Query settings were fixed, so the rows do not compare indexes at matched recall. Latency includes Python call overhead and can vary with system load. Memory is an estimate rather than measured process RAM. Results apply to SIFT image descriptors and may differ on other embeddings.

## Reproduce

From the project folder after the Windows and SIFT setup in [README.md](../../README.md), choose a new output directory.

```powershell
python benchmarks/benchmark_build_sweep.py --sizes 100000 1000000 --queries 200 --repeats 3 --threads 4 --out results/my_build_sweep
python benchmarks/plot_build_sweep.py --out results/my_build_sweep
```

If interrupted, repeat the benchmark command with `--resume`. The script checks the dataset, extension and run settings before skipping completed configurations. A full sweep can take many minutes.
