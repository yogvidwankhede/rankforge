"""Ranking metrics and a paired bootstrap."""
import math
import random


def ndcg(ranked, relevant, k=10):
    """relevant maps doc id -> gain."""
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def recall(ranked, relevant, k=100):
    hits = {d for d, g in relevant.items() if g > 0}
    return len(hits & set(ranked[:k])) / len(hits) if hits else 0.0


def paired_ci(a, b, n_boot=10_000, seed=0):
    """95% interval for mean(a - b) over the same queries."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    r = random.Random(seed)
    means = sorted(sum(r.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def rrf(rankings, k=60):
    """Reciprocal rank fusion."""
    scores = {}
    for ranking in rankings:
        for i, d in enumerate(ranking):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores, key=lambda d: (-scores[d], d))
