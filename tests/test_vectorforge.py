import numpy as np
import pytest

from vectorforge import Index, set_simd

DIM = 48
ANN = {
    "hnsw": ({}, {"ef": 100}, 0.95),
    "ivf": ({"nlist": 40}, {"nprobe": 12}, 0.90),
    "ivfpq": ({"nlist": 40, "m": 12}, {"nprobe": 12, "rerank": 100}, 0.85),
    "lsh": ({"tables": 24, "bits": 9}, {"probes": 8}, 0.80),
}


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(30, 12))
    basis = np.random.default_rng(1).normal(size=(12, DIM))
    z = centers[rng.integers(30, size=n)] + rng.normal(size=(n, 12))
    return (z @ basis + 0.05 * rng.normal(size=(n, DIM))).astype(np.float32)


X, Q = make_data(3000, 2), make_data(50, 3)


def brute(x, q, k, metric):
    if metric == "l2":
        d = ((q[:, None] - x[None]) ** 2).sum(-1)
    else:
        if metric == "cosine":
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
        d = (1 if metric == "cosine" else 0) - q @ x.T
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(d, order, axis=1)


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth)])


def build(kind, metric="l2", x=X, **extra):
    ix = Index(DIM, kind, metric, **{**ANN.get(kind, ({},))[0], **extra})
    ix.add(x)
    return ix


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("simd", [True, False])
def test_flat_matches_numpy(metric, simd):
    set_simd(simd)
    try:
        ids, dists = build("flat", metric).search(Q, 10)
    finally:
        set_simd(True)
    truth, td = brute(X, Q, 10, metric)
    assert recall(ids, truth) > 0.998
    np.testing.assert_allclose(dists, td, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("kind", list(ANN))
def test_ann_recall(kind, metric):
    ids, _ = build(kind, metric).search(Q, 10, **ANN[kind][1])
    assert recall(ids, brute(X, Q, 10, metric)[0]) >= ANN[kind][2]


@pytest.mark.parametrize("kind", ["flat", *ANN])
def test_save_load_delete_and_reinsert(kind, tmp_path):
    ix = build(kind)
    assert ix.remove(7) and not ix.remove(7)
    ix.add(X[7:8] + 0.01, ids=[7])
    assert ix.remove(8)
    ix.save(tmp_path / "i.vf")
    loaded = Index.load(tmp_path / "i.vf")
    assert len(loaded) == len(ix) == len(X) - 1 and loaded.params == ix.params
    params = ANN.get(kind, ({}, {}))[1]
    a, b = ix.search(Q, 10, **params), loaded.search(Q, 10, **params)
    np.testing.assert_array_equal(a[0], b[0])
    assert 8 not in loaded.search(X[8], 10, **params)[0]
    assert loaded.search(X[7], 1, **params)[0][0] == 7


@pytest.mark.parametrize("kind", ["flat", *ANN])
@pytest.mark.parametrize("prefilter", [0.0, 1.0])
def test_metadata_filter(kind, prefilter):
    ix = Index(DIM, kind, **ANN.get(kind, ({},))[0])
    ix.add(X, metadata=[{"parity": i % 2, "rare": i % 100 == 0} for i in range(len(X))])
    for flt, ok in [({"parity": 1}, lambda i: i % 2 == 1), ({"rare": True}, lambda i: i % 100 == 0)]:
        ids, _ = ix.search(Q[0], 5, filter=flt, prefilter=prefilter, **ANN.get(kind, ({}, {}))[1])
        assert all(ok(i) for i in ids if i >= 0)
    assert (ix.search(Q[0], 5, filter={"parity": "none"})[0] == -1).all()


@pytest.mark.parametrize("kind", ["flat", "hnsw", "ivf"])
def test_dynamic_insert_and_compact(kind):
    ix = build(kind, x=X[:2000])
    ix.add(X[2000:])
    for i in range(0, 3000, 3):
        ix.remove(i)
    live = np.array([i for i in range(3000) if i % 3])
    truth = live[brute(X[live], Q, 10, "l2")[0]]
    params = ANN.get(kind, ({}, {}))[1]
    assert recall(ix.search(Q, 10, **params)[0], truth) > 0.9
    before = ix.memory_bytes
    ix.compact()
    assert len(ix) == 2000 and ix.memory_bytes < before
    assert recall(ix.search(Q, 10, **params)[0], truth) > 0.9


def test_parallel_build_and_query():
    ix = Index(DIM, "hnsw")
    ix.add(X, threads=8)
    serial = ix.search(Q, 10, ef=100, threads=1)[0]
    np.testing.assert_array_equal(serial, ix.search(Q, 10, ef=100, threads=8)[0])
    assert recall(serial, brute(X, Q, 10, "l2")[0]) > 0.95


def test_edge_cases_and_errors(tmp_path):
    ix = Index(4, "hnsw")
    assert (ix.search(np.zeros(4), 3)[0] == -1).all()
    ix.add(np.eye(4)[:2])
    assert list(ix.search(np.eye(4)[0], 3)[0]) == [0, 1, -1]
    for bad in (lambda: ix.add(np.ones((1, 5))), lambda: ix.add(np.ones((1, 4)), ids=[0]),
                lambda: ix.add(np.ones((2, 4)), ids=[9, 9]), lambda: ix.add([[np.nan] * 4]),
                lambda: Index(4, "nope"), lambda: Index(4, "hnsw", typo=1), lambda: Index(10, "ivfpq", m=3)):
        with pytest.raises(ValueError):
            bad()
    assert len(ix) == 2  # failed batches leave the index untouched
    (tmp_path / "junk").write_bytes(b"not an index")
    with pytest.raises(RuntimeError):
        Index.load(tmp_path / "junk")


def test_resume_build_after_load_is_identical(tmp_path):
    whole, part = Index(DIM, "hnsw"), Index(DIM, "hnsw")
    whole.add(X, threads=1)
    part.add(X[:1500], threads=1)
    part.save(tmp_path / "half.vf")
    part = Index.load(tmp_path / "half.vf")
    part.add(X[1500:], threads=1)
    assert whole.edges() == part.edges()
