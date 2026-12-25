"""Stages: train <dataset>, dev <dataset>, select, test <dataset>.

    python -m rankforge.run train nfcorpus
    python -m rankforge.run dev nfcorpus
    python -m rankforge.run select
    python -m rankforge.run test nfcorpus
"""
import gzip
import json
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata

from .config import CONFIG, DATA, RESULTS
from .data import DATASETS, load
from .dense import ENCODERS, top_k
from .metrics import evaluate, rrf
from .pipeline import (
    FUSIONS,
    Corpus,
    apply_rerank,
    cross_encoder,
    encode,
    fuse,
    mean_ndcg,
    pair_scores,
    ranked,
)
from .rerank import DEPTHS, RERANKERS, reorder
from .select import choose

FINETUNED = CONFIG["finetune"]["encoders"]
RERANK_BASE = CONFIG["finetune"]["reranker"]["base"]
RUN_DEPTH = 20


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def read(path):
    return json.loads(path.read_text())


def fusion_name(method, param):
    return f"{method}:{param}"


def parse_fusion(name):
    method, param = name.split(":")
    return method, int(param) if method == "rrf" else float(param)


def encoder_keys(name):
    return list(ENCODERS) + [f"{k}@ft" for k in FINETUNED if DATASETS[name]["train"]]


def environment():
    """What a result file was produced with."""
    packages = ("torch", "transformers", "sentence-transformers", "datasets", "numpy")
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], check=False,
                            capture_output=True, text=True).stdout.strip()
    return {"commit": commit, "seed": CONFIG["seed"], "python": platform.python_version(),
            "machine": f"{platform.system()} {platform.machine()}",
            "packages": {p: metadata.version(p) for p in packages}}


def save_runs(path, runs, depth=RUN_DEPTH):
    """The ranked ids behind the metrics, truncated to keep the repository small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cut = {s: {q: docs[:depth] for q, docs in run.items()} for s, run in runs.items()}
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(cut, separators=(",", ":")).encode())


def train(name):
    from .finetune import train_encoder, train_reranker

    docs, queries, splits = load(name)
    corpus = Corpus(name, docs)
    for stale in (DATA / "embeddings" / name).glob("*@ft.npy"):
        stale.unlink()
    out = {}
    for key in FINETUNED:
        out[key] = train_encoder(corpus, key, queries, splits["train"], splits["dev"])
    dev_queries = {q: queries[q] for q in sorted(splits["dev"])}
    lexical, dense = corpus.lexical(dev_queries), corpus.dense("minilm", dev_queries)
    candidates = {q: [(d, 0.0) for d in c]
                  for q, c in fuse(lexical, dense, "rrf", 60).items()}
    out["reranker"] = train_reranker(corpus, queries, splits["train"], splits["dev"], candidates)
    write(RESULTS / "train" / f"{name}.json", {**out, "environment": environment()})


def dev(name):
    docs, queries, splits = load(name)
    qrels = splits["dev"]
    corpus = Corpus(name, docs)
    queries = {q: queries[q] for q in sorted(qrels)}
    lexical = corpus.lexical(queries)
    table = {"queries": len(queries), "bm25": mean_ndcg(ranked(lexical), qrels),
             "encoders": {}, "fusion": {}, "rerank": {}}
    dense = {}
    for key in encoder_keys(name):
        dense[key] = corpus.dense(key, queries)
        table["encoders"][key] = mean_ndcg(ranked(dense[key]), qrels)
        table["fusion"][key] = {
            fusion_name(m, p): mean_ndcg(fuse(lexical, dense[key], m, p), qrels)
            for m, p in FUSIONS}
    encoder = max(table["encoders"], key=table["encoders"].get)
    fusion = max(table["fusion"][encoder], key=table["fusion"][encoder].get)
    candidates = fuse(lexical, dense[encoder], *parse_fusion(fusion))
    for key in list(RERANKERS) + ([f"{RERANK_BASE}@ft"] if DATASETS[name]["train"] else []):
        model = cross_encoder(name, key)
        scores = pair_scores(model, queries, docs, candidates, max(DEPTHS))
        table["rerank"][key] = {
            str(d): mean_ndcg(apply_rerank(candidates, scores, d), qrels) for d in DEPTHS}
    write(RESULTS / "dev" / f"{name}.json", table)


def select():
    tables = {p.stem: read(p) for p in sorted((RESULTS / "dev").glob("*.json"))}
    write(RESULTS / "selected.json", choose(tables))


def test(name):
    selected = read(RESULTS / "selected.json")
    choice = selected.get(name) or selected["pooled"]
    docs, queries, splits = load(name)
    qrels = splits["test"]
    corpus = Corpus(name, docs)
    queries = {q: queries[q] for q in sorted(qrels)}
    lexical = corpus.lexical(queries)
    runs = {"bm25": ranked(lexical)}
    dense = {}
    for key in encoder_keys(name):
        dense[key] = corpus.dense(key, queries)
        runs[f"dense/{key}"] = ranked(dense[key])
    runs["hybrid/minilm-rrf60"] = fuse(lexical, dense["minilm"], "rrf", 60)
    method, param = parse_fusion(choice["fusion"])
    runs["hybrid/selected"] = fuse(lexical, dense[choice["encoder"]], method, param)
    candidates = runs["hybrid/selected"]
    for key, depth in choice["depth"].items():
        model = cross_encoder(name, key)
        scores = pair_scores(model, queries, docs, candidates, depth)
        runs[f"rerank/{key}"] = apply_rerank(candidates, scores, depth)
    write(RESULTS / "test" / f"{name}.json", {
        "dataset": name, "documents": len(docs), "queries": len(queries),
        "query_ids": sorted(qrels), "choice": choice, "environment": environment(),
        "systems": {s: evaluate(run, qrels) for s, run in runs.items()}})
    write(DATA / "runs" / f"{name}.json", runs)
    save_runs(RESULTS / "runs" / f"{name}.json.gz", runs)
    write(RESULTS / "latency" / f"{name}.json", latency(corpus, queries, choice))


def latency(corpus, queries, choice, sample=100):
    """p50 and p95 milliseconds for one query at a time, after a warm-up query."""
    texts = list(queries.values())[:sample]
    models = {k: corpus.encoder(k) for k in {"minilm", choice["encoder"]}}
    rerankers = {k: cross_encoder(corpus.name, k) for k in choice["depth"]}
    method, param = parse_fusion(choice["fusion"])
    millis = {}

    def clock(name, start):
        millis.setdefault(name, []).append(1000 * (time.perf_counter() - start))

    def dense_hits(key, text):
        spec, model = models[key]
        vector = encode(model, [spec["query"] + text])[0]
        return top_k(corpus.matrix(key), corpus.ids, vector, 100)

    for i, text in enumerate([texts[0]] + texts):
        if i == 1:
            millis.clear()
        t = time.perf_counter()
        corpus.bm25.scored(text, 100)
        clock("bm25", t)
        for key in models:
            t = time.perf_counter()
            dense_hits(key, text)
            clock(f"dense/{key}", t)
        t = time.perf_counter()
        hits = dense_hits("minilm", text)
        rrf([[d for d, _ in corpus.bm25.scored(text, 100)], [d for d, _ in hits]], 60)
        clock("hybrid/minilm-rrf60", t)
        t = time.perf_counter()
        hits = dense_hits(choice["encoder"], text)
        head = fuse({0: corpus.bm25.scored(text, 100)}, {0: hits}, method, param)[0]
        clock("hybrid/selected", t)
        hybrid_ms = millis["hybrid/selected"][-1]
        for key, depth in choice["depth"].items():
            t = time.perf_counter()
            scores = rerankers[key].predict([(text, corpus.docs[d]) for d in head[:depth]],
                                            batch_size=64, show_progress_bar=False)
            reorder(head, dict(zip(head[:depth], map(float, scores))), depth)
            millis.setdefault(f"rerank/{key}", []).append(
                hybrid_ms + 1000 * (time.perf_counter() - t))
    return {name: {"p50_ms": statistics.median(v),
                   "p95_ms": sorted(v)[int(0.95 * (len(v) - 1))]} for name, v in millis.items()}


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    {"train": train, "dev": dev, "select": select, "test": test}[stage](*args)
