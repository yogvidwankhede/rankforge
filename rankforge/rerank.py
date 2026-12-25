"""Cross-encoder registry and head reranking."""

RERANKERS = {
    "minilm-l6": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "minilm-l12": "cross-encoder/ms-marco-MiniLM-L-12-v2",
    "bge-reranker": "BAAI/bge-reranker-base",
}
DEPTHS = (10, 30, 100)


def reorder(ranked, scores, depth):
    """Sort the first `depth` documents by score (ties keep their order); keep the tail."""
    head = ranked[:depth]
    order = sorted(range(len(head)), key=lambda i: -scores[head[i]])
    return [head[i] for i in order] + ranked[depth:]
