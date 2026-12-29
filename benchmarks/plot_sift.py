"""Plot the measured SIFT results produced by benchmark_sift.py."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/sift")
    args = parser.parse_args()
    out = Path(args.out)
    with (out / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    metadata = out / "metadata.json"
    metric = json.loads(metadata.read_text(encoding="utf-8")).get("metric", "") if metadata.exists() else ""
    sizes = sorted({int(r["n"]) for r in rows})
    selected = sizes[-2:]
    fig, axes = plt.subplots(1, len(selected), figsize=(7 * len(selected), 5), squeeze=False)
    fig.suptitle(f"SIFT1M · {metric}")
    for ax, n in zip(axes[0], selected):
        for kind in ("flat", "hnsw", "ivf", "ivfpq", "lsh"):
            group = [r for r in rows if int(r["n"]) == n and r["index"] == kind]
            if group:
                group.sort(key=lambda r: float(r["latency_ms"]))
                ax.plot([float(r["recall_at_k"]) for r in group],
                        [float(r["latency_ms"]) for r in group], "o-", label=kind)
        ax.set(xlabel="Recall@10", ylabel="Mean query latency (ms)", yscale="log",
               title=f"SIFT1M subset, N={n:,}")
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "recall_latency.png", dpi=150)
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"SIFT1M · {metric}")
    settings = {"flat": {}, "hnsw": {"ef": 40}, "ivf": {"nprobe": 16},
                "ivfpq": {"nprobe": 16}, "lsh": {"probes": 8}}
    for kind, setting in settings.items():
        group = sorted((r for r in rows if r["index"] == kind
                        and json.loads(r["search_params"]) == setting), key=lambda r: int(r["n"]))
        if group:
            ns = [int(r["n"]) for r in group]
            ax.plot(ns, [float(r["latency_ms"]) for r in group], "o-", label=kind)
            bx.plot(ns, [float(r["recall_at_k"]) for r in group], "o-", label=kind)
    ax.set(xscale="log", yscale="log", xlabel="Vectors", ylabel="Mean latency (ms)",
           title="Query latency at fixed settings")
    bx.set(xscale="log", xlabel="Vectors", ylabel="Recall@10", title="Recall at fixed settings")
    for a in (ax, bx):
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
