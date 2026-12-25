"""Recall against exact search, and latency, for FAISS indexes."""
import time

import numpy as np


def recall_at_k(found, exact):
    """Mean fraction of each exact top-k row that appears in the matching found row."""
    return float(np.mean([len(set(f) & set(e)) / len(e)
                          for f, e in zip(found.tolist(), exact.tolist(), strict=True)]))


def timed_search(index, queries, k):
    """Search one query at a time; return (neighbour rows, per-query milliseconds)."""
    rows, millis = [], []
    for q in queries:
        start = time.perf_counter()
        _, found = index.search(q[None, :], k)
        millis.append(1000 * (time.perf_counter() - start))
        rows.append(found[0])
    return np.stack(rows), np.array(millis)


def sweep(vectors, queries, k=10):
    """Recall-latency points for exact, HNSW, IVF-Flat and IVF-PQ indexes."""
    import faiss

    faiss.omp_set_num_threads(1)
    dim = vectors.shape[1]
    cells = max(1, int(4 * len(vectors) ** 0.5))
    ip = faiss.METRIC_INNER_PRODUCT
    builds = [
        ("flat", lambda: faiss.IndexFlatIP(dim), None, [None]),
        ("hnsw", lambda: faiss.IndexHNSWFlat(dim, 32, ip), "efSearch",
         [16, 32, 64, 128, 256, 512]),
        ("ivf", lambda: faiss.index_factory(dim, f"IVF{cells},Flat", ip), "nprobe",
         [1, 4, 16, 64, 128]),
        ("ivfpq", lambda: faiss.index_factory(dim, f"IVF{cells},PQ{dim // 8}", ip), "nprobe",
         [1, 4, 16, 64, 128]),
    ]
    exact, points = None, []
    for name, make, knob, values in builds:
        start = time.perf_counter()
        index = make()
        index.train(vectors)
        index.add(vectors)
        build = time.perf_counter() - start
        size = len(faiss.serialize_index(index))
        for value in values:
            if knob:
                faiss.ParameterSpace().set_index_parameter(index, knob, value)
            found, millis = timed_search(index, queries, k)
            if exact is None:
                exact = found
            points.append({"index": name, "param": knob, "value": value,
                           "recall@10": recall_at_k(found, exact),
                           "p50_ms": float(np.percentile(millis, 50)),
                           "p95_ms": float(np.percentile(millis, 95)),
                           "build_s": build, "bytes": size})
    return points
