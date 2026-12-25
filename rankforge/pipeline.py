"""Build each system's run for one dataset split."""
import statistics

import numpy as np

from .bm25 import BM25
from .config import CONFIG
from .config import DATA as CACHE
from .data import drop_self
from .dense import ENCODERS, top_k
from .metrics import evaluate, rrf, weighted
from .rerank import RERANKERS, reorder

FUSIONS = ([("rrf", k) for k in CONFIG["fusion"]["rrf_k"]]
           + [("weighted", a) for a in CONFIG["fusion"]["weighted_alpha"]])


def mean_ndcg(run, qrels):
    return statistics.mean(evaluate(run, qrels)["ndcg@10"])


def fuse(lexical, dense, method, param, k=100):
    """Fuse two {query: [(doc, score)]} maps into {query: [doc]}."""
    if method == "rrf":
        return {q: rrf([[d for d, _ in lexical[q]], [d for d, _ in dense[q]]], param)[:k]
                for q in lexical}
    return {q: weighted(lexical[q], dense[q], param)[:k] for q in lexical}


def ranked(hits):
    return {q: [d for d, _ in h] for q, h in hits.items()}


class Corpus:
    """A corpus with its BM25 index and lazily built, cached dense matrices."""

    def __init__(self, name, docs):
        self.name, self.docs = name, docs
        self.bm25 = BM25(docs, **CONFIG["bm25"])
        self.ids = self.bm25.ids
        self._matrices = {}

    def encoder(self, key):
        """(spec, model) for a registry key or a fine-tuned '<key>@ft' checkpoint."""
        from sentence_transformers import SentenceTransformer

        base = key.split("@")[0]
        spec = ENCODERS[base]
        if "@" in key:
            return spec, SentenceTransformer(str(CACHE / "models" / self.name / base))
        return spec, SentenceTransformer(spec["model"], revision=spec["revision"])

    def matrix(self, key, model=None):
        if key not in self._matrices:
            path = CACHE / "embeddings" / self.name / f"{key}.npy"
            if path.exists():
                self._matrices[key] = np.load(path)
            else:
                spec, loaded = (ENCODERS[key.split("@")[0]], model) if model else self.encoder(key)
                matrix = encode(loaded, [spec["passage"] + self.docs[d] for d in self.ids])
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, matrix)
                self._matrices[key] = matrix
        return self._matrices[key]

    def lexical(self, queries):
        return {q: drop_self(q, self.bm25.scored(text, 101))[:100] for q, text in queries.items()}

    def dense(self, key, queries):
        spec, model = self.encoder(key)
        matrix = self.matrix(key, model)
        vectors = encode(model, [spec["query"] + t for t in queries.values()])
        return {q: drop_self(q, top_k(matrix, self.ids, v, 101))[:100]
                for q, v in zip(queries, vectors, strict=True)}


def encode(model, texts):
    return model.encode(texts, normalize_embeddings=True, batch_size=64,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def cross_encoder(dataset, key):
    from sentence_transformers import CrossEncoder

    base = key.split("@")[0]
    if "@" in key:
        return CrossEncoder(str(CACHE / "models" / dataset / f"rerank-{base}"), max_length=512)
    spec = RERANKERS[base]
    return CrossEncoder(spec["model"], revision=spec["revision"], max_length=512)


def pair_scores(model, queries, docs, candidates, depth):
    """{query: {doc: score}} for the first `depth` candidates of each query."""
    pairs = [(q, d) for q in candidates for d in candidates[q][:depth]]
    values = model.predict([(queries[q], docs[d]) for q, d in pairs],
                           batch_size=64, show_progress_bar=False)
    out = {q: {} for q in candidates}
    for (q, d), v in zip(pairs, values, strict=True):
        out[q][d] = float(v)
    return out


def apply_rerank(candidates, scores, depth):
    return {q: reorder(c, scores[q], depth) for q, c in candidates.items()}
