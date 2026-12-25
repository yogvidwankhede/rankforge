"""Recall-latency curves on a dataset's dense matrix.

    python -m rankforge.ann_bench trec-covid bge-small
"""
import json
import sys
from pathlib import Path

from .ann import sweep
from .data import load
from .pipeline import Corpus, encode


def main(name, key="bge-small", queries=200):
    docs, text, splits = load(name)
    corpus = Corpus(name, docs)
    spec, model = corpus.encoder(key)
    matrix = corpus.matrix(key, model)
    # test query texts only; no relevance judgments are used here
    sample = [spec["query"] + text[q] for q in sorted(text)[: int(queries)]]
    points = sweep(matrix, encode(model, sample))
    path = Path(f"results/ann/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": name, "encoder": key, "vectors": len(matrix),
                                "dim": matrix.shape[1], "queries": len(sample),
                                "points": points}, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
