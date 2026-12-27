"""Demo web app: semantic document search and an HNSW traversal visualiser.

  python app/server.py                  # bundled sample sentences
  python app/server.py --docs ~/notes   # every paragraph of your .txt / .md files
"""
import argparse
import json
import re
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from vectorforge import Index

HERE = Path(__file__).parent


def load_docs(folder):
    if not folder:
        return [json.loads(line) for line in open(HERE / "sample_docs.jsonl", encoding="utf-8")]
    docs = []
    for path in sorted(Path(folder).expanduser().rglob("*")):
        if path.suffix.lower() in (".txt", ".md") and path.is_file():
            for part in re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="ignore")):
                if len(part.split()) >= 5:
                    docs.append({"topic": path.stem, "text": part.strip()[:1000]})
    return docs


def make_embedder(docs):
    """Sentence-Transformers if installed; otherwise hashed TF-IDF (keyword matching only)."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return "all-MiniLM-L6-v2", lambda texts: model.encode(texts, normalize_embeddings=True)
    except Exception as e:
        print(f"sentence-transformers unavailable ({type(e).__name__}); using keyword TF-IDF instead")
    dim = 2048
    bucket = lambda text: [zlib.crc32(w.encode()) % dim for w in re.findall(r"\w+", text.lower())]
    df = np.zeros(dim)
    for d in docs:
        df[list(set(bucket(d["text"])))] += 1
    idf = np.log((1 + len(docs)) / (1 + df))

    def embed(texts):
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for b in bucket(text):
                out[i, b] += idf[b]
        return out

    return "keyword TF-IDF", embed


class App:
    def __init__(self, folder):
        self.docs = load_docs(folder)
        if not self.docs:
            raise SystemExit("no paragraphs found to index")
        self.model, self.embed = make_embedder(self.docs)
        vectors = self.embed([d["text"] for d in self.docs])
        self.index = Index(vectors.shape[1], "hnsw", "cosine")
        self.index.add(vectors, metadata=[{"topic": d["topic"]} for d in self.docs])

        rng = np.random.default_rng(3)  # 2-D points so the graph can be drawn
        self.points = rng.random((600, 2)).astype(np.float32)
        self.graph = Index(2, "hnsw", "l2", M=6, ef_construction=60)
        self.graph.add(self.points, threads=1)
        self.exact = Index(2, "flat")
        self.exact.add(self.points)

    def route(self, path, q):
        if path == "/meta":
            return {"model": self.model, "count": len(self.docs),
                    "topics": sorted({d["topic"] for d in self.docs})}
        if path == "/search":
            text = q.get("q", "").strip()
            if not text:
                return []
            flt = {"topic": q["topic"]} if q.get("topic") else None
            ids, dists = self.index.search(self.embed([text])[0], 5, filter=flt)
            # With cosine, 1.0 means nothing in common; hide those.
            return [{**self.docs[i], "score": round(float(1 - d), 3)}
                    for i, d in zip(ids, dists) if i >= 0 and d < 0.999]
        if path == "/graph":
            return {"points": self.points.tolist(), "edges": [e[:3] for e in self.graph.edges()]}
        if path == "/trace":
            point = [float(q["x"]), float(q["y"])]
            ef = min(max(int(q.get("ef", 12)), 5), 100)
            return {"steps": self.graph.trace(point, ef),
                    "found": self.graph.search(point, 5, ef=ef)[0].tolist(),
                    "exact": self.exact.search(point, 5)[0].tolist()}
        return None


def serve(app, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            status, kind = 200, "application/json"
            try:
                if url.path == "/":
                    kind, body = "text/html; charset=utf-8", (HERE / "index.html").read_bytes()
                else:
                    result = app.route(url.path, {k: v[0] for k, v in parse_qs(url.query).items()})
                    status = 404 if result is None else 200
                    body = json.dumps(result).encode()
            except (KeyError, ValueError) as e:
                status, body = 400, json.dumps({"error": str(e)}).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"{len(app.docs)} documents indexed ({app.model}). Open http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", help="folder of .txt/.md files to search")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    serve(App(a.docs), a.port)
