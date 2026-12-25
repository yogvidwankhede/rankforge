"""Encoder registry and exact dense search."""
import numpy as np

from .config import CONFIG

ENCODERS = CONFIG["encoders"]


def top_k(matrix, ids, vector, k=100):
    """Exact inner-product search; ties go to the earlier row."""
    scores = matrix @ vector
    k = min(k, len(ids))
    rows = np.argpartition(-scores, k - 1)[:k]
    rows = rows[np.lexsort((rows, -scores[rows]))]
    return [(ids[i], float(scores[i])) for i in rows]
