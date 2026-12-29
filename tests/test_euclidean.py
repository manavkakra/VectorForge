import subprocess
import sys

import numpy as np
import pytest

from vectorforge import Index, euclidean_distance, set_simd


@pytest.mark.parametrize("simd", [False, True])
def test_euclidean_distance(simd):
    set_simd(simd)
    try:
        assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5)
        assert euclidean_distance([3, 4], [3, 4]) == 0
        a = np.arange(19, dtype=np.float32)
        b = a[::-1].copy()
        assert euclidean_distance(a, b) == pytest.approx(np.linalg.norm(a - b), rel=1e-6)
    finally:
        set_simd(True)


@pytest.mark.parametrize("a,b", [([], []), ([1], [1, 2]), ([[1]], [[2]]),
                                  ([np.nan], [0]), ([0], [np.inf])])
def test_euclidean_invalid_vectors(a, b):
    with pytest.raises(ValueError):
        euclidean_distance(a, b)


@pytest.mark.parametrize("kind,build_params,search_params", [
    ("flat", {}, {}),
    ("hnsw", {"M": 8}, {"ef": 80}),
    ("ivf", {"nlist": 16}, {"nprobe": 16}),
    ("ivfpq", {"nlist": 16, "m": 4, "keep_raw": 0}, {"nprobe": 16}),
    ("ivfpq", {"nlist": 16, "m": 4, "keep_raw": 1}, {"nprobe": 16, "rerank": 50}),
    ("lsh", {"tables": 16, "bits": 6}, {"probes": 7}),
])
def test_euclidean_index_and_persistence(kind, build_params, search_params, tmp_path):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(512, 16)).astype(np.float32)
    q = rng.normal(size=(12, 16)).astype(np.float32)
    squared = Index(16, kind, "l2", **build_params)
    euclidean = Index(16, kind, "euclidean", **build_params)
    squared.add(x, threads=1)
    euclidean.add(x, threads=1)
    ids_sq, d_sq = squared.search(q, 10, **search_params)
    ids, distances = euclidean.search(q, 10, **search_params)
    np.testing.assert_array_equal(ids, ids_sq)
    np.testing.assert_allclose(distances, np.sqrt(d_sq), rtol=2e-6, atol=1e-6)
    assert euclidean.metric == "euclidean"
    path = tmp_path / "euclidean.vf"
    euclidean.save(path)
    loaded = Index.load(path)
    assert loaded.metric == "euclidean"
    ids_loaded, d_loaded = loaded.search(q, 10, **search_params)
    np.testing.assert_array_equal(ids_loaded, ids)
    np.testing.assert_array_equal(d_loaded, distances)
    if kind == "flat":
        expected = np.linalg.norm(q[:, None, :] - x[ids], axis=2)
        np.testing.assert_allclose(distances, expected, rtol=2e-6)


def test_euclidean_cli(tmp_path):
    vectors = tmp_path / "vectors.npy"
    query = tmp_path / "query.npy"
    index = tmp_path / "index.vf"
    np.save(vectors, np.array([[0, 0], [3, 4]], dtype=np.float32))
    np.save(query, np.array([[0, 0]], dtype=np.float32))
    subprocess.run([sys.executable, "-m", "vectorforge", "build", str(vectors), str(index),
                    "--kind", "flat", "--metric", "euclidean"], check=True, capture_output=True)
    result = subprocess.run([sys.executable, "-m", "vectorforge", "query", str(index), str(query), "-k", "2"],
                            check=True, capture_output=True, text=True)
    assert "1:5.0000" in result.stdout
