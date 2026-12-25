"""BEIR datasets and the splits defined in docs/protocol.md."""

# name -> (has train split, dev source)
DATASETS = {
    "scifact": ("train", "carved"),
    "nfcorpus": ("train", "dev"),
    "fiqa": ("train", "dev"),
    "arguana": (None, None),
    "scidocs": (None, None),
    "trec-covid": (None, None),
}


def carve(qrels, every=5):
    """Split queries into (train, dev): every `every`-th id in sorted order is dev."""
    ids = sorted(qrels)
    dev = set(ids[::every])
    return ({q: qrels[q] for q in ids if q not in dev},
            {q: qrels[q] for q in ids if q in dev})


def qrel_dict(rows):
    """Rows of query-id, corpus-id, score -> {query: {doc: grade}}, dropping unjudged queries."""
    out = {}
    for row in rows:
        out.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = max(0, int(row["score"]))
    return {q: rel for q, rel in out.items() if any(rel.values())}


def load(name):
    """Return (docs, queries, splits) where splits maps split name -> qrels."""
    from datasets import load_dataset

    has_train, dev_source = DATASETS[name]
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    docs = {str(d["_id"]): f"{d['title']}. {d['text']}".strip(". ") for d in corpus}
    text = {str(q["_id"]): q["text"] for q in queries}
    splits = load_dataset(f"BeIR/{name}-qrels")
    # Hugging Face names the BEIR dev split "validation".
    out = {"test": qrel_dict(splits["test"])}
    if has_train:
        out["train"] = qrel_dict(splits["train"])
        if dev_source == "carved":
            out["train"], out["dev"] = carve(out["train"])
        else:
            out["dev"] = qrel_dict(splits["validation" if "validation" in splits else "dev"])
    return docs, text, out


def drop_self(query_id, hits):
    """Remove the query's own document from [(doc, score)] (ArguAna shares ids)."""
    return [(d, s) for d, s in hits if d != query_id]
