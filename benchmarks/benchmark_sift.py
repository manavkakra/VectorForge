"""Reproducible SIFT1M benchmark for the from-scratch VectorForge indexes.

Requires h5py and the ANN-Benchmarks sift-128-euclidean.hdf5 file.
"""
import argparse
import csv
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from vectorforge import Index, _core

FIELDS = ["n", "dim", "index", "build_params", "search_params", "recall_at_k",
          "latency_ms", "p95_ms", "speedup", "build_s", "estimated_index_mb",
          "official_id_recall_at_k"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "logical_cpus": __import__("os").cpu_count(),
            "python": sys.version, "numpy": np.__version__, "h5py": h5py.__version__}
    if sys.platform == "win32":
        command = ("$p=Get-CimInstance Win32_Processor | Select-Object -First 1; "
                   "$c=Get-CimInstance Win32_ComputerSystem; "
                   "@{cpu=$p.Name; physical_cores=$p.NumberOfCores; "
                   "logical_cpus=$p.NumberOfLogicalProcessors; "
                   "ram_bytes=$c.TotalPhysicalMemory} | ConvertTo-Json -Compress")
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                    capture_output=True, text=True, check=True, timeout=30)
            info.update(json.loads(result.stdout))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return info


def recall(found, truth, k):
    return float(np.mean([len(set(a[a >= 0]) & set(b)) / k for a, b in zip(found, truth)]))


def measure(index, queries, k, repeats, params):
    for q in queries[:5]:
        index.search(q, k, **params)
    times = []
    ids = []
    for repeat in range(repeats):
        for q in queries:
            start = time.perf_counter_ns()
            found, _ = index.search(q, k, **params)
            times.append((time.perf_counter_ns() - start) / 1e6)
            if repeat == 0:
                ids.append(found)
    return np.asarray(ids), float(np.mean(times)), float(np.percentile(times, 95))


def configurations(n):
    yield "hnsw", {"M": 16, "ef_construction": 200, "seed": 42}, [
        {"ef": v} for v in (20, 40, 80, 160)]
    yield "ivf", {"nlist": min(256, max(1, int(n ** 0.5))), "seed": 42}, [
        {"nprobe": v} for v in (1, 4, 16, 64)]
    yield "ivfpq", {"nlist": min(256, max(1, int(n ** 0.5))), "m": 16,
                     "keep_raw": 0, "seed": 42}, [{"nprobe": v} for v in (1, 4, 16, 64)]
    yield "lsh", {"tables": 16, "bits": 12, "seed": 42}, [
        {"probes": v} for v in (1, 4, 8, 13)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="data/sift/sift-128-euclidean.hdf5")
    ap.add_argument("--out", help="output directory (defaults to results/sift or results/sift_euclidean)")
    ap.add_argument("--metric", choices=["l2", "euclidean"], default="l2",
                    help="l2 returns squared distances; euclidean returns their square roots")
    ap.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000, 100000, 1000000])
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4, help="build workers; queries are serial")
    ap.add_argument("--kinds", nargs="+", default=["hnsw", "ivf", "ivfpq", "lsh"],
                    choices=["hnsw", "ivf", "ivfpq", "lsh"])
    args = ap.parse_args()
    if min(args.sizes) < 1 or args.queries < 1 or args.repeats < 1 or args.threads < 1:
        ap.error("sizes, queries, repeats and threads must be positive")
    out = Path(args.out or ("results/sift" if args.metric == "l2" else "results/sift_euclidean"))
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.dataset, "r") as f:
        if max(args.sizes) > len(f["train"]) or args.queries > len(f["test"]):
            ap.error("requested sizes exceed dataset")
        if f["train"].shape[1] != 128:
            ap.error("expected 128-dimensional SIFT1M")
        qids = np.sort(np.random.default_rng(42).choice(len(f["test"]), args.queries, replace=False))
        q = np.asarray(f["test"][qids], dtype=np.float32)
        official_ids = np.asarray(f["neighbors"][qids, :10])
        official_dist = np.asarray(f["distances"][qids, :10])
        info = {"started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
                "machine": machine_info(), "dataset_sha256": sha256(args.dataset),
                "extension_sha256": sha256(_core.__file__), "query_sample_seed": 42,
                "query_indices": qids.tolist(), "k": 10,
                "metric": "squared L2" if args.metric == "l2" else "Euclidean",
                "query_threads": 1, "build_threads": args.threads,
                "timing": "mean and p95 of individual Python calls after 5 warmups",
                "memory": "VectorForge estimated index bytes, excludes allocator overhead"}
        (out / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for n in args.sizes:
                print(f"Loading {n:,} vectors", flush=True)
                x = np.asarray(f["train"][:n], dtype=np.float32)
                start = time.perf_counter()
                flat = Index(128, "flat", args.metric)
                flat.add(x, threads=1)
                build = time.perf_counter() - start
                truth, exact_d = flat.search(q, 10, threads=1)
                if n == len(f["train"]):
                    euclidean_d = np.sqrt(exact_d) if args.metric == "l2" else exact_d
                    np.testing.assert_allclose(euclidean_d, official_dist, rtol=1e-5, atol=1e-3)
                _, baseline, p95 = measure(flat, q, 10, args.repeats, {})

                def report(kind, bp, sp, ids, mean, tail, seconds, index):
                    row = {"n": n, "dim": 128, "index": kind, "build_params": json.dumps(bp, sort_keys=True),
                           "search_params": json.dumps(sp, sort_keys=True),
                           "recall_at_k": round(recall(ids, truth, 10), 5),
                           "latency_ms": round(mean, 5), "p95_ms": round(tail, 5),
                           "speedup": round(baseline / mean, 3), "build_s": round(seconds, 3),
                           "estimated_index_mb": round(index.memory_bytes / 1e6, 3),
                           "official_id_recall_at_k": round(recall(ids, official_ids, 10), 5)
                           if n == len(f["train"]) else ""}
                    writer.writerow(row)
                    stream.flush()
                    print(f"n={n:,} {kind} {sp}: recall={row['recall_at_k']:.4f} "
                          f"mean={mean:.3f}ms build={seconds:.1f}s", flush=True)

                report("flat", {}, {}, truth, baseline, p95, build, flat)
                del flat
                gc.collect()
                for kind, bp, settings in configurations(n):
                    if kind not in args.kinds:
                        continue
                    print(f"Building {kind} {bp}", flush=True)
                    start = time.perf_counter()
                    index = Index(128, kind, args.metric, **bp)
                    index.add(x, threads=args.threads)
                    build = time.perf_counter() - start
                    for sp in settings:
                        ids, mean, tail = measure(index, q, 10, args.repeats, sp)
                        report(kind, bp, sp, ids, mean, tail, build, index)
                    del index
                    gc.collect()
                del x
                gc.collect()


if __name__ == "__main__":
    main()
