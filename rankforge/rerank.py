"""Cross-encoder registry and head reranking."""
from .config import CONFIG

RERANKERS = CONFIG["rerankers"]
DEPTHS = CONFIG["rerank_depths"]


def reorder(ranked, scores, depth):
    """Sort the first `depth` documents by score (ties keep their order); keep the tail."""
    head = ranked[:depth]
    order = sorted(range(len(head)), key=lambda i: -scores[head[i]])
    return [head[i] for i in order] + ranked[depth:]
