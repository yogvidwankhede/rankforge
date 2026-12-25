"""Ranking metrics and fusion."""
import math


def ndcg(ranked, relevant, k=10):
    """relevant maps doc id -> gain."""
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(i + 2)
                for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def recall(ranked, relevant, k=100):
    hits = {d for d, g in relevant.items() if g > 0}
    return len(hits & set(ranked[:k])) / len(hits) if hits else 0.0


def mrr(ranked, relevant, k=10):
    for i, d in enumerate(ranked[:k]):
        if relevant.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(run, qrels):
    """Per-query metrics, in sorted query order, for run: query id -> ranked doc ids."""
    queries = sorted(qrels)
    return {"ndcg@10": [ndcg(run[q], qrels[q]) for q in queries],
            "recall@100": [recall(run[q], qrels[q]) for q in queries],
            "mrr@10": [mrr(run[q], qrels[q]) for q in queries]}


def rrf(rankings, k=60):
    """Reciprocal rank fusion."""
    scores = {}
    for ranking in rankings:
        for i, d in enumerate(ranking):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores, key=lambda d: (-scores[d], d))


def weighted(a, b, alpha):
    """Fuse two [(doc, score)] lists: (1-alpha)*minmax(a) + alpha*minmax(b)."""
    out = {}
    for hits, weight in ((a, 1 - alpha), (b, alpha)):
        if not hits:
            continue
        low = min(s for _, s in hits)
        span = max(s for _, s in hits) - low
        for d, s in hits:
            out[d] = out.get(d, 0.0) + weight * ((s - low) / span if span else 1.0)
    return sorted(out, key=lambda d: (-out[d], d))
