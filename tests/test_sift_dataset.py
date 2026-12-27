"""Optional integration checks against the downloaded SIFT1M dataset."""
from pathlib import Path

import numpy as np
import pytest

from vectorforge import Index

h5py = pytest.importorskip("h5py")
DATASET = Path(__file__).resolve().parents[1] / "data/sift/sift-128-euclidean.hdf5"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="SIFT1M dataset not downloaded")


def test_sift_shapes_and_official_distances():
    with h5py.File(DATASET, "r") as f:
        assert f["train"].shape == (1_000_000, 128)
        assert f["test"].shape == (10_000, 128)
        assert f["neighbors"].shape == (10_000, 100)
        q = f["test"][:16]
        official = f["neighbors"][:16, :10]
        expected = f["distances"][:16, :10]
        # Check the published distances directly against the source vectors.
        unique, inverse = np.unique(official, return_inverse=True)
        vectors = f["train"][unique][inverse].reshape(16, 10, 128)
        actual = np.linalg.norm(vectors - q[:, None, :], axis=2)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-3)


def test_sift_exact_matches_official_top_k():
    with h5py.File(DATASET, "r") as f:
        index = Index(128, "flat", "l2")
        index.add(f["train"][:], threads=1)
        _, distances = index.search(f["test"][:16], 10, threads=1)
        # Equal-distance ties can have different IDs, so compare distances.
        np.testing.assert_allclose(np.sqrt(distances), f["distances"][:16, :10],
                                   rtol=1e-5, atol=1e-3)


def test_sift_hnsw_and_roundtrip(tmp_path):
    with h5py.File(DATASET, "r") as f:
        x, q = f["train"][:10_000], f["test"][:50]
    exact = Index(128, "flat", "l2")
    exact.add(x, threads=1)
    graph = Index(128, "hnsw", "l2", M=16, seed=42)
    graph.add(x, threads=1)
    truth = exact.search(q, 10)[0]
    found = graph.search(q, 10, ef=100)[0]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
    assert recall >= 0.90
    path = tmp_path / "sift.vf"
    graph.save(path)
    loaded = Index.load(path)
    np.testing.assert_array_equal(loaded.search(q, 10, ef=100)[0], found)


@pytest.mark.parametrize("kind,build_params,search_params,min_recall", [
    ("ivf", {"nlist": 100}, {"nprobe": 100}, 1.0),
    ("ivfpq", {"nlist": 100, "m": 16, "keep_raw": 0}, {"nprobe": 16}, 0.55),
    ("lsh", {"tables": 16, "bits": 12}, {"probes": 13}, 0.80),
])
def test_sift_other_indexes(kind, build_params, search_params, min_recall):
    with h5py.File(DATASET, "r") as f:
        x, q = f["train"][:10_000], f["test"][:50]
    exact = Index(128, "flat", "l2")
    exact.add(x, threads=1)
    index = Index(128, kind, "l2", **build_params)
    index.add(x, threads=1)
    truth = exact.search(q, 10)[0]
    found = index.search(q, 10, **search_params)[0]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
    assert recall >= min_recall
