"""Command line: python -m vectorforge {build,query,info} ..."""
import argparse
import time

import numpy as np

from . import Index


def main():
    ap = argparse.ArgumentParser(prog="vectorforge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build an index from a .npy array of shape (n, dim)")
    b.add_argument("data")
    b.add_argument("output")
    b.add_argument("--kind", default="hnsw", choices=["flat", "hnsw", "ivf", "ivfpq", "lsh"])
    b.add_argument("--metric", default="l2", choices=["l2", "euclidean", "cosine", "dot"])
    b.add_argument("--param", action="append", default=[], metavar="NAME=INT", help="e.g. M=32")
    q = sub.add_parser("query", help="search with queries from a .npy file")
    q.add_argument("index")
    q.add_argument("queries")
    q.add_argument("-k", type=int, default=10)
    q.add_argument("--ef", type=int, default=64)
    q.add_argument("--nprobe", type=int, default=8)
    sub.add_parser("info", help="describe a saved index").add_argument("index")
    a = ap.parse_args()

    try:
        if a.cmd == "build":
            x = np.load(a.data)
            params = dict(p.split("=", 1) for p in a.param)
            ix = Index(x.shape[1], a.kind, a.metric, **params)
            t = time.perf_counter()
            ix.add(x)
            ix.save(a.output)
            print(f"built {a.kind} over {len(ix)} vectors in {time.perf_counter() - t:.2f}s -> {a.output}")
        elif a.cmd == "query":
            ix = Index.load(a.index)
            queries = np.atleast_2d(np.load(a.queries))
            ids, dists = ix.search(queries, a.k, ef=a.ef, nprobe=a.nprobe)
            for n, (row, ds) in enumerate(zip(ids, dists)):
                print(f"query {n}: " + "  ".join(f"{i}:{d:.4f}" for i, d in zip(row, ds) if i >= 0))
        else:
            ix = Index.load(a.index)
            print(f"kind={ix.kind} metric={ix.metric} dim={ix.dim} size={len(ix)} "
                  f"memory={ix.memory_bytes / 1e6:.1f}MB params={ix.params}")
    except (OSError, ValueError, RuntimeError) as e:
        ap.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
