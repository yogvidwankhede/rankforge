"""Small search API over one dataset.

    python -m rankforge.serve scifact --port 8000
"""
import argparse
from typing import Literal

from .metrics import rrf
from .rerank import reorder

Mode = Literal["bm25", "dense", "hybrid", "rerank"]


class Engine:
    """lexical(query) and dense(query) return ranked doc ids; rerank(query, ids) returns
    {id: score}."""

    def __init__(self, docs, lexical, dense, rerank, depth=30):
        self.docs, self.lexical, self.dense, self.rerank = docs, lexical, dense, rerank
        self.depth = depth

    def search(self, query, mode="hybrid", k=10):
        if mode == "bm25":
            ids = self.lexical(query)
        elif mode == "dense":
            ids = self.dense(query)
        else:
            ids = rrf([self.lexical(query), self.dense(query)])
            if mode == "rerank":
                ids = reorder(ids, self.rerank(query, ids[: self.depth]), self.depth)
        return [{"id": d, "text": self.docs[d][:300]} for d in ids[:k]]


def create_app(engine):
    from fastapi import FastAPI
    from pydantic import BaseModel, Field

    class Request(BaseModel):
        query: str = Field(min_length=1, max_length=2000)
        mode: Mode = "hybrid"
        k: int = Field(10, ge=1, le=100)

    app = FastAPI(title="rankforge")

    @app.get("/health")
    def health():
        return {"documents": len(engine.docs)}

    @app.post("/search")
    def search(request: Request):
        return {"results": engine.search(request.query, request.mode, request.k)}

    return app


def build(dataset, encoder="bge-small", reranker="minilm-l6"):
    from .data import load
    from .dense import top_k
    from .pipeline import Corpus, cross_encoder, encode

    docs, _, _ = load(dataset)
    corpus = Corpus(dataset, docs)
    spec, model = corpus.encoder(encoder)
    matrix = corpus.matrix(encoder, model)
    cross = cross_encoder(dataset, reranker)

    def dense(query):
        vector = encode(model, [spec["query"] + query])[0]
        return [d for d, _ in top_k(matrix, corpus.ids, vector, 100)]

    def rerank(query, ids):
        scores = cross.predict([(query, docs[d]) for d in ids], show_progress_bar=False)
        return dict(zip(ids, map(float, scores), strict=True))

    return Engine(docs, corpus.bm25.search, dense, rerank)


def main():
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--encoder", default="bge-small")
    parser.add_argument("--reranker", default="minilm-l6")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    engine = build(args.dataset, args.encoder, args.reranker)
    uvicorn.run(create_app(engine), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
