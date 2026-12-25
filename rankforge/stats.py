"""Paired significance tests over per-query scores."""
import numpy as np


def _diffs(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not a.size:
        raise ValueError("need two equal-length, non-empty score lists")
    return a - b


def bootstrap_ci(a, b, n_boot=10_000, seed=0, level=0.95):
    """Percentile bootstrap interval for mean(a - b)."""
    d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, d.size, (min(1000, n_boot - s), d.size))].mean(1)
                            for s in range(0, n_boot, 1000)])
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def randomization_p(a, b, n_perm=100_000, seed=0):
    """Two-sided paired randomization (sign-flip) test of mean(a - b) = 0."""
    d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    observed = abs(d.sum()) - 1e-12
    extreme = 0
    for s in range(0, n_perm, 1000):
        signs = rng.integers(0, 2, (min(1000, n_perm - s), d.size), dtype=np.int8) * 2 - 1
        extreme += int((np.abs(signs @ d) >= observed).sum())
    return (extreme + 1) / (n_perm + 1)


def holm(pvalues):
    """Holm step-down adjusted p-values, returned in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
