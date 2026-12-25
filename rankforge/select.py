"""Choose configurations from dev results. Never reads anything from a test split."""
import statistics


def best(table):
    """Key with the highest value; ties go to the earlier key."""
    return max(table, key=table.get)


def choose(dev):
    """dev: dataset -> {'encoders': {key: ndcg}, 'fusion': {key: {name: ndcg}},
    'rerank': {key: {depth: ndcg}}}. Returns per-dataset choices plus the pooled
    choice used for datasets without a dev split."""
    out = {name: _one(table) for name, table in dev.items()}
    shared = [t for t in dev.values()]
    pooled = {
        "encoders": _mean([{k: v for k, v in t["encoders"].items() if "@" not in k}
                           for t in shared]),
        "fusion": {e: _mean([t["fusion"][e] for t in shared])
                   for e in shared[0]["fusion"] if "@" not in e},
        "rerank": {r: _mean([t["rerank"][r] for t in shared])
                   for r in shared[0]["rerank"] if "@" not in r},
    }
    out["pooled"] = _one(pooled)
    return out


def _mean(tables):
    return {k: statistics.mean(t[k] for t in tables) for k in tables[0]}


def _one(table):
    encoder = best(table["encoders"])
    return {"encoder": encoder, "fusion": best(table["fusion"][encoder]),
            "depth": {r: int(best(d)) for r, d in table["rerank"].items()}}
