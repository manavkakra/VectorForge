"""Compare index construction parameters on SIFT1M."""
import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from benchmark_sift import machine_info, measure, recall, sha256
from vectorforge import Index, _core

FIELDS = [
    "n", "dim", "metric", "index", "sweep_parameter", "sweep_value",
    "build_params", "search_params", "recall_at_k", "latency_ms", "p95_ms",
    "speedup", "build_s", "estimated_index_mb",
]


def configurations():
    yield "hnsw", "M", (8, 16, 32), {"ef": 80}, {"ef_construction": 200, "seed": 42}
    yield "ivf", "nlist", (128, 256, 512), {"nprobe": 16}, {"seed": 42}
    yield "ivfpq", "m", (8, 16, 32), {"nprobe": 16}, {"nlist": 256, "keep_raw": 0, "seed": 42}
    yield "lsh", "bits", (8, 12, 16), {"probes": 8}, {"tables": 16, "seed": 42}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/sift/sift-128-euclidean.hdf5")
    parser.add_argument("--out", default="results/sift_build_sweep")
    parser.add_argument("--metric", choices=("l2", "euclidean"), default="euclidean")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100000, 1000000])
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="skip completed configurations in this output")
    args = parser.parse_args()
    if min(args.sizes) < 10 or min(args.queries, args.repeats, args.threads) < 1:
        parser.error("sizes must be at least 10 and other counts must be positive")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("sizes must be unique")

    out = Path(args.out)
    results = out / "results.csv"
    metadata = out / "metadata.json"
    if args.resume and not (results.exists() and metadata.exists()):
        parser.error("--resume requires an existing results.csv and metadata.json")
    if not args.resume and (results.exists() or metadata.exists()):
        parser.error("output already exists; choose another --out or use --resume")
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.dataset, "r") as dataset:
        if dataset["train"].shape[1] != 128 or max(args.sizes) > len(dataset["train"]):
            parser.error("expected 128-dimensional SIFT data and available sizes")
        if args.queries > len(dataset["test"]):
            parser.error("requested more queries than available")
        qids = np.sort(np.random.default_rng(42).choice(len(dataset["test"]), args.queries, replace=False))
        queries = np.asarray(dataset["test"][qids], dtype=np.float32)
        settings = {
            "dataset_sha256": sha256(args.dataset), "extension_sha256": sha256(_core.__file__),
            "metric": args.metric, "sizes": args.sizes, "queries": args.queries,
            "query_sample_seed": 42, "query_indices": qids.tolist(), "k": 10,
            "repeats": args.repeats, "build_threads": args.threads, "query_threads": 1,
            "configurations": list(configurations()),
        }
        # JSON normalisation makes tuple/list comparisons stable on resume.
        settings = json.loads(json.dumps(settings))
        completed = {}
        if args.resume:
            previous = json.loads(metadata.read_text(encoding="utf-8"))
            if any(previous.get(key) != value for key, value in settings.items()):
                parser.error("existing run settings or file hashes differ")
            with results.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    completed[(int(row["n"]), row["index"], row["sweep_value"])] = row
        else:
            settings.update({"started_utc": datetime.now(timezone.utc).isoformat(),
                             "machine": machine_info(),
                             "memory": "estimated index MB, excludes allocator overhead",
                             "timing": "individual Python calls after five warmups"})
            metadata.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

        with results.open("a" if args.resume else "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if not args.resume:
                writer.writeheader()
                stream.flush()

            def record(n, kind, parameter, value, bp, sp, ids, mean, p95, build, index, baseline):
                row = {
                    "n": n, "dim": 128, "metric": args.metric, "index": kind,
                    "sweep_parameter": parameter, "sweep_value": value,
                    "build_params": json.dumps(bp, sort_keys=True),
                    "search_params": json.dumps(sp, sort_keys=True),
                    "recall_at_k": round(recall(ids, truth, 10), 5),
                    "latency_ms": round(mean, 5), "p95_ms": round(p95, 5),
                    "speedup": round(baseline / mean, 3), "build_s": round(build, 3),
                    "estimated_index_mb": round(index.memory_bytes / 1e6, 3),
                }
                writer.writerow(row)
                stream.flush()
                print(f"N={n:,} {kind} {parameter}={value}: recall={row['recall_at_k']:.4f} "
                      f"latency={mean:.3f}ms build={build:.1f}s", flush=True)

            for n in args.sizes:
                x = np.asarray(dataset["train"][:n], dtype=np.float32)
                start = time.perf_counter()
                flat = Index(128, "flat", args.metric)
                flat.add(x, threads=1)
                build = time.perf_counter() - start
                truth, _ = flat.search(queries, 10, threads=1)
                flat_key = (n, "flat", "")
                if flat_key in completed:
                    baseline = float(completed[flat_key]["latency_ms"])
                else:
                    ids, baseline, p95 = measure(flat, queries, 10, args.repeats, {})
                    record(n, "flat", "", "", {}, {}, ids, baseline, p95, build, flat, baseline)
                del flat
                gc.collect()

                for kind, parameter, values, search, fixed in configurations():
                    for value in values:
                        if (n, kind, str(value)) in completed:
                            continue
                        params = {**fixed, parameter: value}
                        start = time.perf_counter()
                        index = Index(128, kind, args.metric, **params)
                        index.add(x, threads=args.threads)
                        build = time.perf_counter() - start
                        ids, mean, p95 = measure(index, queries, 10, args.repeats, search)
                        record(n, kind, parameter, value, params, search, ids, mean, p95,
                               build, index, baseline)
                        del index
                        gc.collect()
                del x


if __name__ == "__main__":
    main()
