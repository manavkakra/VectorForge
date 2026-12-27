# VectorForge

VectorForge is a vector search engine with a C++17 core, Python API, CLI and web demo.
Distance calculations and indexes are implemented in the project.

## Features

- Exact search and HNSW, IVF, IVF-PQ and LSH indexes
- L2, cosine and dot-product ranking
- Configurable Top-K, bulk insertion, deletion and metadata filtering
- Index save/load, parallel queries and an interactive HNSW visualisation

## Installation

Use Python 3.9 or newer and a C++17 compiler. On Windows, install Visual Studio Build Tools
with the Desktop development with C++ workload and Windows SDK. The Windows build targets
AVX2. On Linux, install GCC or Clang and the Python development headers. The x86-64 build
targets the local CPU.

Create and activate a virtual environment from the project folder.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and test runner.

```bash
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

The editable install compiles the C++ extension. A clean Windows installation and import
were verified in a temporary virtual environment.

## SIFT1M dataset

SIFT1M contains 1,000,000 128-dimensional image descriptors, 10,000 query vectors and
published nearest neighbours. The [ANN-Benchmarks dataset page](https://github.com/erikbern/ann-benchmarks#data-sets)
describes the format. Download the [HDF5 file](https://ann-benchmarks.com/sift-128-euclidean.hdf5)
to run the SIFT integration tests and benchmarks. The download is about 501 MiB and is stored
locally under `data/`.

Install the optional benchmark dependencies first.

```bash
python -m pip install -r requirements-sift.txt
```

**Windows PowerShell**

```powershell
New-Item -ItemType Directory -Force data/sift | Out-Null
curl.exe -fL -o data/sift/sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
```

**Linux**

```bash
mkdir -p data/sift
curl -fL -o data/sift/sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
```

The SHA-256 of the file used for the recorded results is
`dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`.

## Tests

Run the full suite after installing the SIFT dependencies and downloading the dataset.

```bash
python -m pytest -q
```

The recorded Windows 11 run completed with **41 passed in 17.18 s**.

| Test suite | Result |
|---|---|
| Core functionality and correctness | 35 passed |
| SIFT1M integration | 6 passed |

The SIFT tests check dataset distances, exact search against published neighbours, and
approximate indexes and persistence. SIFT tests are skipped when the optional dependency
or dataset is unavailable.

## Python API

The example indexes the first 10,000 SIFT vectors and queries a held-out vector.

```python
import h5py
from vectorforge import Index

with h5py.File("data/sift/sift-128-euclidean.hdf5", "r") as dataset:
    vectors = dataset["train"][:10_000]
    query = dataset["test"][0]

index = Index(128, kind="hnsw", metric="l2", M=16)
index.add(vectors, threads=4)
ids, distances = index.search(query, k=10, ef=80)
print(ids, distances)

index.save("data/sift/demo.vf")
loaded = Index.load("data/sift/demo.vf")
```

Results are ordered by increasing distance. L2 returns squared Euclidean distance, cosine
returns `1 - cosine`, and dot-product ranking returns `-dot`.

## Command line

Prepare NumPy files from the downloaded SIFT dataset.

```bash
python -c "import h5py, numpy as np; f=h5py.File('data/sift/sift-128-euclidean.hdf5','r'); np.save('data/sift/base_10k.npy',f['train'][:10000]); np.save('data/sift/query_3.npy',f['test'][:3]); f.close()"
python -m vectorforge build data/sift/base_10k.npy data/sift/demo.vf --kind hnsw --param M=16
python -m vectorforge query data/sift/demo.vf data/sift/query_3.npy -k 10 --ef 80
python -m vectorforge info data/sift/demo.vf
```

## SIFT1M benchmark results

The recorded run used an AMD Ryzen 5 7520U, Windows 11 and 16 GB RAM. It sampled 200 held-out
queries, timed three passes with one query thread and requested four build workers. Recall@10
is measured against exact Flat search. Latencies include Python call overhead.

| Vectors | Flat mean (ms) | HNSW mean (ms) | HNSW Recall@10 | Speed-up |
|---:|---:|---:|---:|---:|
| 1,000 | 0.0223 | 0.0334 | 1.0000 | 0.67x |
| 10,000 | 0.3392 | 0.1017 | 0.9995 | 3.33x |
| 100,000 | 3.3981 | 0.2010 | 0.9960 | 16.90x |
| 1,000,000 | 31.8554 | 0.3217 | 0.9825 | 99.02x |

HNSW uses `M=16`, `ef_construction=200` and `ef=80`. Timings depend on the machine and system
load. Parallel HNSW construction can also vary between runs.

| Index at 1M | Recall@10 | Mean ms | Build s | Estimated index MB |
|---|---:|---:|---:|---:|
| Flat | 1.0000 | 31.8554 | 1.761 | 521.0 |
| HNSW, ef=80 | 0.9825 | 0.3217 | 203.507 | 682.5 |
| IVF, nprobe=16 | 0.9785 | 9.8891 | 3.473 | 529.1 |
| IVF-PQ, nprobe=16 | 0.5395 | 1.1066 | 9.925 | 33.3 |
| LSH, probes=8 | 0.9885 | 23.8139 | 11.630 | 587.2 |

Memory values are index estimates and exclude allocator overhead. See the
[full results](results/sift/results.csv), [machine metadata](results/sift/metadata.json),
[recall/latency plot](results/sift/recall_latency.png) and [scaling plot](results/sift/scaling.png).

To reproduce the benchmark after downloading SIFT1M, choose a new output directory to
preserve the recorded results.

```bash
python benchmarks/benchmark_sift.py --sizes 1000 10000 100000 1000000 --queries 200 --repeats 3 --threads 4 --out results/my_sift_run
python benchmarks/plot_sift.py --out results/my_sift_run
```

The full 1M run can take several minutes. The benchmark writes its CSV and metadata to `--out`.

## Web demo

```bash
python app/server.py
```

Open `http://127.0.0.1:8000` for document search and the HNSW traversal visualisation.
Use `python app/server.py --docs path/to/notes` to index your own `.txt` and `.md` files.
For semantic embeddings, install `sentence-transformers` before starting the app. The model
downloads on first use. The app uses keyword TF-IDF when the model is unavailable.

## Project layout

| Path | Contents |
|---|---|
| `include/vectorforge/` | C++ indexes and distance kernels |
| `src/` and `vectorforge/` | Python bindings, API and CLI |
| `app/` | Web demo and sample documents |
| `tests/` | Core and SIFT integration tests |
| `benchmarks/` and `results/sift/` | SIFT benchmark scripts and recorded results |

See [DESIGN.md](DESIGN.md) for architecture, complexity, benchmark methodology and limitations.
