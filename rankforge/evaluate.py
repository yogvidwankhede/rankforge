"""Compare BM25, dense, hybrid and reranked retrieval on SciFact (BEIR)."""
import json
import statistics
import time

from datasets import load_dataset
from sentence_transformers import CrossEncoder, SentenceTransformer

from .bm25 import BM25
from .metrics import ndcg, paired_ci, recall, rrf

DENSE = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load():
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")
    docs = {str(d["_id"]): f"{d['title']}. {d['text']}" for d in corpus}
    rel = {}
    for row in qrels:
        rel.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = row["score"]
    text = {str(q["_id"]): q["text"] for q in queries}
    return docs, {q: text[q] for q in sorted(rel)}, rel


def main():
    docs, queries, rel = load()
    ids = list(docs)
    bm25 = BM25(docs)
    encoder = SentenceTransformer(DENSE)
    reranker = CrossEncoder(RERANK, max_length=512)
    start = time.monotonic()
    matrix = encoder.encode([docs[i] for i in ids], normalize_embeddings=True, batch_size=64)
    index_seconds = time.monotonic() - start

    runs = {"bm25": {}, "dense": {}, "hybrid": {}, "hybrid+rerank": {}}
    millis = {name: [] for name in runs}
    for q, text in queries.items():
        t0 = time.monotonic()
        lexical = bm25.search(text)
        t1 = time.monotonic()
        scores = matrix @ encoder.encode(text, normalize_embeddings=True)
        dense = [ids[i] for i in (-scores).argsort()[:100]]
        t2 = time.monotonic()
        hybrid = rrf([lexical, dense])[:100]
        head = hybrid[:30]
        order = reranker.predict([(text, docs[d]) for d in head]).argsort()[::-1]
        reranked = [head[i] for i in order] + hybrid[30:]
        t3 = time.monotonic()
        runs["bm25"][q], runs["dense"][q] = lexical, dense
        runs["hybrid"][q], runs["hybrid+rerank"][q] = hybrid, reranked
        millis["bm25"].append(1000 * (t1 - t0))
        millis["dense"].append(1000 * (t2 - t1))
        millis["hybrid"].append(1000 * (t2 - t0))
        millis["hybrid+rerank"].append(1000 * (t3 - t0))

    per_query = {n: [ndcg(run[q], rel[q]) for q in queries] for n, run in runs.items()}
    summary = {"dataset": "BeIR/scifact test", "queries": len(queries), "documents": len(docs),
               "index_seconds": index_seconds, "systems": {}}
    for name, run in runs.items():
        low, high = paired_ci(per_query[name], per_query["bm25"])
        summary["systems"][name] = {
            "ndcg@10": statistics.mean(per_query[name]),
            "recall@100": statistics.mean(recall(run[q], rel[q]) for q in queries),
            "ndcg@10_minus_bm25_ci95": [low, high],
            "latency_p50_ms": statistics.median(millis[name]),
        }
    with open("results/scifact.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
