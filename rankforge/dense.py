"""Encoder registry and exact dense search."""
import numpy as np

ENCODERS = {
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "query": "", "passage": ""},
    "bge-small": {"model": "BAAI/bge-small-en-v1.5", "passage": "",
                  "query": "Represent this sentence for searching relevant passages: "},
    "e5-small": {"model": "intfloat/e5-small-v2", "query": "query: ", "passage": "passage: "},
    "bge-base": {"model": "BAAI/bge-base-en-v1.5", "passage": "",
                 "query": "Represent this sentence for searching relevant passages: "},
}


def top_k(matrix, ids, vector, k=100):
    """Exact inner-product search; ties go to the earlier row."""
    scores = matrix @ vector
    k = min(k, len(ids))
    rows = np.argpartition(-scores, k - 1)[:k]
    rows = rows[np.lexsort((rows, -scores[rows]))]
    return [(ids[i], float(scores[i])) for i in rows]
