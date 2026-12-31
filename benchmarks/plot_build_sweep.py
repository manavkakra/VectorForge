"""Plot SIFT construction-parameter sweeps from benchmark_build_sweep.py."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INDEXES = (
    ("hnsw", "HNSW", "M"),
    ("ivf", "IVF", "nlist"),
    ("ivfpq", "IVF-PQ", "m"),
    ("lsh", "LSH", "bits"),
)
METRICS = (
    ("recall_at_k", "Recall@10", False),
    ("latency_ms", "Mean latency (ms)", True),
    ("build_s", "Build time (s)", True),
    ("estimated_index_mb", "Estimated memory (MB)", True),
)


def plot_size(rows, n, metric, out):
    selected = [row for row in rows if int(row["n"]) == n]
    baseline = next((row for row in selected if row["index"] == "flat"), None)
    fig, axes = plt.subplots(len(INDEXES), len(METRICS), figsize=(16, 12), squeeze=False)
    for i, (kind, label, parameter) in enumerate(INDEXES):
        group = sorted((row for row in selected if row["index"] == kind),
                       key=lambda row: int(row["sweep_value"]))
        for j, (field, title, logarithmic) in enumerate(METRICS):
            ax = axes[i, j]
            if group:
                values = [int(row["sweep_value"]) for row in group]
                ax.plot(values, [float(row[field]) for row in group], "o-", color=f"C{i}")
                ax.set_xticks(values)
            if baseline:
                ax.axhline(float(baseline[field]), color="0.5", linestyle="--", linewidth=1,
                           label="Flat baseline" if i == 0 and j == 0 else None)
            if logarithmic:
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, 1.05)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(label)
            ax.set_xlabel(parameter)
            ax.grid(alpha=.25)
    if baseline:
        axes[0, 0].legend(loc="lower right", fontsize="small")
    fig.suptitle(f"SIFT1M build-parameter sweep · {metric} · N={n:,}")
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out / f"build_sweep_{n}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/sift_build_sweep"))
    args = parser.parse_args()
    with (args.out / "results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("results.csv has no measurements")
    for n in sorted({int(row["n"]) for row in rows}):
        plot_size(rows, n, rows[0]["metric"], args.out)


if __name__ == "__main__":
    main()
