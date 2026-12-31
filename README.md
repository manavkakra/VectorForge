# VectorForge

VectorForge is an in-memory vector search engine with a C++17 core, Python API, CLI and web demo. It implements exact search and four approximate indexes from scratch.

## Installation

Install Python 3.9 or newer and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the Desktop development with C++ workload and Windows SDK. The Windows build requires an AVX2-capable CPU.

From the project folder in PowerShell, create a virtual environment and install the package.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install pytest
```

The editable install compiles the C++ extension.

## SIFT1M setup

The [ANN-Benchmarks SIFT1M dataset](https://github.com/erikbern/ann-benchmarks#data-sets) contains one million 128-dimensional image descriptors, 10,000 queries and published nearest neighbours. Download the [HDF5 file](https://ann-benchmarks.com/sift-128-euclidean.hdf5) to run the integration tests and benchmarks.

```powershell
python -m pip install -r requirements-sift.txt
New-Item -ItemType Directory -Force data/sift | Out-Null
curl.exe -fL -o data/sift/sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
```

The recorded dataset SHA-256 is `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`.

## Tests

```powershell
python -m pytest -q
```

The recorded Windows 11 run passed **55 tests in 11.58 s**, including six SIFT1M integration tests. SIFT tests are skipped if the dataset or optional dependency is missing.

## Usage

This example builds an HNSW index from the first 10,000 SIFT vectors and searches with a held-out query.

```python
import h5py
from vectorforge import Index

with h5py.File("data/sift/sift-128-euclidean.hdf5", "r") as dataset:
    vectors = dataset["train"][:10_000]
    query = dataset["test"][0]

index = Index(128, kind="hnsw", metric="euclidean", M=16)
index.add(vectors, threads=4)
ids, distances = index.search(query, k=10, ef=80)
print(ids, distances)

index.save("data/sift/demo.vf")
loaded = Index.load("data/sift/demo.vf")
```

Search scores are lower-is-better. The supported metrics are `l2` (squared Euclidean), `euclidean`, `cosine` (`1 - cosine`) and `dot` (negative dot product). Index kinds are `flat`, `hnsw`, `ivf`, `ivfpq` and `lsh`.

For CLI commands and options, run `python -m vectorforge --help`. Start the document search and graph visualisation demo with `python app/server.py`, then open `http://127.0.0.1:8000`. The demo uses keyword TF-IDF unless `sentence-transformers` is available. To enable semantic embeddings, install it with `python -m pip install sentence-transformers`.

## SIFT1M benchmark results

The recorded runs used Windows 11, an AMD Ryzen 5 7520U and 16 GB RAM. Each metric was measured separately on the same 200 held-out queries. Queries ran on one thread for three timed passes, with four build workers requested.

The table shows selected settings at one million vectors. Recall@10 is the mean fraction of exact Flat Top-10 IDs retrieved. Speed-up is relative to Flat for the same metric and size. Memory is the estimated index size.

| Index | Metric | Recall@10 | Mean ms | Speed-up | Build s | Est. MB |
|---|---|---:|---:|---:|---:|---:|
| Flat | Squared L2 | 1.0000 | 31.8554 | 1.00x | 1.761 | 521.0 |
| Flat | Euclidean | 1.0000 | 35.2414 | 1.00x | 1.841 | 521.0 |
| HNSW, ef=80 | Squared L2 | 0.9825 | 0.3217 | 99.02x | 203.507 | 682.5 |
| HNSW, ef=80 | Euclidean | 0.9825 | 0.3619 | 97.38x | 210.273 | 682.5 |
| IVF, nprobe=16 | Squared L2 | 0.9785 | 9.8890 | 3.22x | 3.473 | 529.1 |
| IVF, nprobe=16 | Euclidean | 0.9785 | 10.5255 | 3.35x | 3.685 | 529.1 |
| IVF-PQ, nprobe=16 | Squared L2 | 0.5395 | 1.1066 | 28.79x | 9.925 | 33.3 |
| IVF-PQ, nprobe=16 | Euclidean | 0.5395 | 1.1729 | 30.05x | 10.686 | 33.3 |
| LSH, probes=8 | Squared L2 | 0.9885 | 23.8139 | 1.34x | 11.630 | 587.2 |
| LSH, probes=8 | Euclidean | 0.9885 | 22.5512 | 1.56x | 12.304 | 587.2 |

HNSW gave the lowest latency among the high-recall settings shown, with the longest build time. IVF-PQ used substantially less estimated memory at lower recall. Timings include Python call overhead and may vary between runs.

Full size and parameter sweeps are in the [squared-L2 CSV](results/sift/results.csv) and [Euclidean CSV](results/sift_euclidean/results.csv). See the [L2 recall/latency plot](results/sift/recall_latency.png), [Euclidean recall/latency plot](results/sift_euclidean/recall_latency.png) and [run metadata](results/sift/metadata.json).

Memory trade-offs are shown in the [L2 plot](results/sift/memory_tradeoffs.png) and [Euclidean plot](results/sift_euclidean/memory_tradeoffs.png). They compare estimated index memory by dataset size and against recall and latency at the largest size.

To reproduce the experiments, use new output directories to preserve the recorded results.

```powershell
python benchmarks/benchmark_sift.py --sizes 1000 10000 100000 1000000 --queries 200 --repeats 3 --threads 4 --out results/my_sift_run
python benchmarks/plot_sift.py --out results/my_sift_run
python benchmarks/benchmark_sift.py --metric euclidean --out results/my_euclidean_run
python benchmarks/plot_sift.py --out results/my_euclidean_run
```

## Build-parameter experiments

The [SIFT1M build sweep analysis](results/sift_build_sweep/analysis.md) compares HNSW `M`, IVF `nlist`, PQ `m` and LSH `bits` at 100K and 1M vectors. The [CSV](results/sift_build_sweep/results.csv) and [1M plot](results/sift_build_sweep/build_sweep_1000000.png) show recall, latency, build time and estimated memory.

At 1M vectors, HNSW M=16 reached 0.9825 recall at 0.412 ms, while M=32 reached 0.9925 at 0.583 ms with a larger index and longer build. See the analysis for the IVF, IVF-PQ and LSH trade-offs and reproduction commands.

See [DESIGN.md](DESIGN.md) for architecture, algorithm details, experiment methodology and limitations.
