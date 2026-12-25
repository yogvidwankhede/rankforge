"""Recall-latency curves on a dataset's dense matrix.

    python -m rankforge.ann_bench trec-covid bge-small

Encoding (torch) and searching (faiss) run in separate processes: on macOS the two
libraries each ship an OpenMP runtime and abort when loaded together.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import RESULTS


def main(name, key="bge-small", queries=200):
    from .data import load
    from .pipeline import CACHE, Corpus, encode

    docs, text, _ = load(name)
    corpus = Corpus(name, docs)
    spec, model = corpus.encoder(key)
    corpus.matrix(key, model)
    # query texts only; no relevance judgments are used here
    sample = [spec["query"] + text[q] for q in sorted(text)[: int(queries)]]
    vectors = CACHE / "embeddings" / name / f"{key}.queries.npy"
    np.save(vectors, encode(model, sample))
    subprocess.run([sys.executable, "-m", "rankforge.ann_bench", "--search", name, key,
                    str(vectors)], check=True)


def search(name, key, query_path):
    from .ann import sweep

    matrix = np.load(Path(query_path).with_name(f"{key}.npy"))
    sample = np.load(query_path)
    path = RESULTS / "ann" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": name, "encoder": key, "vectors": len(matrix),
                                "dim": matrix.shape[1], "queries": len(sample),
                                "points": sweep(matrix, sample)}, indent=1) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    search(*args[1:]) if args[0] == "--search" else main(*args)
