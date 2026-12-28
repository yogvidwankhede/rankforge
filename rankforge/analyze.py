"""Error analysis: where each step helps, hurts, and what nothing solves.

Examples are saved as ids only: several BEIR datasets restrict redistribution of their text.

    python -m rankforge.analyze nfcorpus
"""
import json
import statistics
import sys

from .bm25 import tokenize
from .config import DATA, RESULTS

TERCILES = ("low", "mid", "high")


def overlap(query, documents):
    """Largest fraction of distinct query terms found in any one relevant document."""
    terms = set(tokenize(query))
    if not terms or not documents:
        return 0.0
    return max(len(terms & set(tokenize(d))) / len(terms) for d in documents)


def terciles(values):
    """Label each value low, mid or high by rank (equal thirds)."""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    labels = [""] * len(values)
    for rank, i in enumerate(order):
        labels[i] = TERCILES[3 * rank // len(values)]
    return labels


def win_tie_loss(a, b, margin=1e-9):
    return {"wins": sum(x > y + margin for x, y in zip(a, b, strict=True)),
            "ties": sum(abs(x - y) <= margin for x, y in zip(a, b, strict=True)),
            "losses": sum(x < y - margin for x, y in zip(a, b, strict=True))}


def compare(systems, pairs, strata):
    """For each (new, old) pair: win/tie/loss and mean nDCG@10 change per stratum."""
    out = {}
    for new, old in pairs:
        a, b = systems[new]["ndcg@10"], systems[old]["ndcg@10"]
        entry = win_tie_loss(a, b)
        for axis, labels in strata.items():
            entry[axis] = {
                label: statistics.mean(x - y for x, y, z in zip(a, b, labels, strict=True)
                                       if z == label)
                for label in TERCILES if label in labels}
        out[f"{new} vs {old}"] = entry
    return out


def main(name):
    from .data import load

    result = json.loads((RESULTS / "test" / f"{name}.json").read_text())
    runs = json.loads((DATA / "runs" / f"{name}.json").read_text())
    docs, queries, splits = load(name)
    qrels, ids, systems = splits["test"], result["query_ids"], result["systems"]
    relevant = {q: [docs[d] for d, g in qrels[q].items() if g > 0 and d in docs] for q in ids}
    lexical_overlap = [overlap(queries[q], relevant[q]) for q in ids]
    strata = {"term_overlap": terciles(lexical_overlap),
              "query_length": terciles([len(tokenize(queries[q])) for q in ids])}
    pairs = [("dense/minilm", "bm25"), ("hybrid/selected", "bm25")]
    pairs += [(s, "hybrid/selected") for s in systems if s.startswith("rerank/")]

    unsolved = [i for i in range(len(ids))
                if all(s["ndcg@10"][i] == 0 for s in systems.values())]
    examples = {}
    for new, old in pairs:
        delta = [a - b for a, b in zip(systems[new]["ndcg@10"], systems[old]["ndcg@10"],
                                       strict=True)]
        order = sorted(range(len(ids)), key=lambda i: (delta[i], ids[i]))
        examples[f"{new} vs {old}"] = {
            label: [{"query_id": ids[i], "delta": delta[i],
                     "top_document_id": runs[new][ids[i]][0]}
                    for i in picked if delta[i]]
            for label, picked in (("worst", order[:3]), ("best", order[::-1][:3]))}
    out = {"dataset": name,
           "mean_term_overlap": statistics.mean(lexical_overlap),
           "unsolved_by_all": len(unsolved),
           # a relevant document outside the top 100 cannot be fixed by reranking
           "hybrid_recall@100_below_1": sum(r < 1 for r in
                                            systems["hybrid/selected"]["recall@100"]),
           "queries": len(ids),
           "comparisons": compare(systems, pairs, strata),
           "examples": examples}
    path = RESULTS / "analysis" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
