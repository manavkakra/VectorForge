"""VectorForge: a vector search engine written from scratch (C++ core, Python API)."""
import numpy as np

from . import _core
from ._core import euclidean_distance, set_simd

__all__ = ["Index", "euclidean_distance", "set_simd"]


class Index:
    """kind: 'flat' | 'hnsw' | 'ivf' | 'ivfpq' | 'lsh'.
    metric: 'l2' | 'euclidean' | 'cosine' | 'dot'.

    Distances are "smaller is better": squared L2, Euclidean, 1 - cosine, or -dot.
    """

    def __init__(self, dim, kind="hnsw", metric="l2", **params):
        self._ix = _core.make_index(kind, dim, metric, {k: int(v) for k, v in params.items()})

    @classmethod
    def load(cls, path):
        self = cls.__new__(cls)
        self._ix = _core.load(str(path))
        return self

    def add(self, vectors, ids=None, metadata=None, threads=0):
        """Bulk insert. ids are assigned automatically if omitted; returns them."""
        x = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if ids is None:
            ids = np.arange(self._ix.next_id, self._ix.next_id + len(x))
        ids = np.atleast_1d(np.asarray(ids, dtype=np.int64))
        meta = [] if metadata is None else [{str(k): str(v) for k, v in m.items()} for m in metadata]
        self._ix.add(x, ids, meta, threads)
        return ids

    def search(self, queries, k=10, filter=None, ef=64, nprobe=8, rerank=0, probes=4,
               prefilter=0.10, threads=1):
        """Returns (ids, distances); 1-D for a single query. Missing results have id -1."""
        q = np.asarray(queries, dtype=np.float32)
        single = q.ndim == 1
        flt = {str(a): str(b) for a, b in (filter or {}).items()}
        ids, dists = self._ix.search(np.atleast_2d(q), k, ef, nprobe, rerank, probes, prefilter, flt, threads)
        return (ids[0], dists[0]) if single else (ids, dists)

    def remove(self, id):
        return self._ix.remove(int(id))

    def compact(self, threads=0):
        self._ix.compact(threads)

    def save(self, path):
        self._ix.save(str(path))

    def trace(self, query, ef=16):
        """HNSW only: (layer, from_id, to_id, distance) for every edge examined."""
        return self._ix.trace(np.atleast_2d(np.asarray(query, dtype=np.float32)), ef)

    def edges(self):
        return self._ix.edges()

    def __len__(self):
        return len(self._ix)

    def __getattr__(self, name):
        if name == "_ix":
            raise AttributeError(name)
        return getattr(self._ix, name)
