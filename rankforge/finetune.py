"""Fine-tune an encoder or the MiniLM reranker on a train split; keep the best dev epoch."""
import random

from .config import CONFIG, SEED
from .dense import top_k
from .pipeline import CACHE, apply_rerank, cross_encoder, encode, mean_ndcg, pair_scores, ranked


def release_memory():
    """Return cached GPU memory between training and scoring (Apple MPS only)."""
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def pairs_with_negatives(corpus, queries, qrels, negatives, seed=SEED):
    """(query, positive, [hard negatives]) using unjudged BM25 results as negatives."""
    rng = random.Random(seed)
    out = []
    for q in sorted(qrels):
        pool = [d for d in corpus.bm25.search(queries[q], 100) if d not in qrels[q] and d != q]
        for doc in sorted(d for d, g in qrels[q].items() if g > 0 and d in corpus.docs):
            out.append((q, doc, rng.sample(pool, min(negatives, len(pool)))))
    return out


def train_encoder(corpus, key, queries, train, dev):
    import torch

    cfg = CONFIG["finetune"]["encoder"]
    epochs, batch = cfg["epochs"], cfg["batch"]
    torch.manual_seed(SEED)
    spec, model = corpus.encoder(key)
    examples = [e for e in pairs_with_negatives(corpus, queries, train, cfg["negatives"]) if e[2]]
    random.Random(SEED).shuffle(examples)
    examples = examples[:cfg["max_pairs"]]
    dev_queries = {q: queries[q] for q in sorted(dev)}

    def score():
        model.eval()
        matrix = encode(model, [spec["passage"] + corpus.docs[d] for d in corpus.ids])
        vectors = encode(model, [spec["query"] + t for t in dev_queries.values()])
        run = {q: [d for d, _ in top_k(matrix, corpus.ids, v, 101) if d != q]
               for q, v in zip(dev_queries, vectors, strict=True)}
        return mean_ndcg(run, dev)

    out = CACHE / "models" / corpus.name / key
    history = [score()]
    model.save(str(out))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    # training steps use shorter inputs (memory); scoring and saving keep the model's own length
    full_length = model.max_seq_length
    train_length = min(full_length, CONFIG["finetune"]["train_max_length"])

    def embed(texts):
        features = {k: v.to(model.device) if hasattr(v, "to") else v
                    for k, v in model.preprocess(texts).items()}
        return torch.nn.functional.normalize(model(features)["sentence_embedding"], dim=1)

    for _ in range(epochs):
        model.train()
        model.max_seq_length = train_length
        random.Random(SEED + len(history)).shuffle(examples)
        for start in range(0, len(examples), batch):
            chunk = examples[start:start + batch]
            anchors = embed([spec["query"] + queries[q] for q, _, _ in chunk])
            docs = [d for _, d, _ in chunk] + [n for _, _, ns in chunk for n in ns]
            targets = embed([spec["passage"] + corpus.docs[d] for d in docs])
            logits = anchors @ targets.T / cfg["temperature"]
            # a document judged relevant to the anchor is not a negative for it
            for i, (q, _, _) in enumerate(chunk):
                for j, d in enumerate(docs):
                    if j != i and train[q].get(d, 0) > 0:
                        logits[i, j] = float("-inf")
            loss = torch.nn.functional.cross_entropy(
                logits, torch.arange(len(chunk), device=logits.device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        model.max_seq_length = full_length
        release_memory()
        history.append(score())
        if history[-1] > max(history[:-1]):
            model.save(str(out))
    return {"train_pairs": len(examples), "dev_ndcg@10_by_epoch": history,
            "best_epoch": max(range(len(history)), key=history.__getitem__)}


def train_reranker(corpus, queries, train, dev, candidates):
    """candidates: {query: [(doc, score)]} dev results to rerank when scoring an epoch."""
    import torch

    cfg = CONFIG["finetune"]["reranker"]
    depth, epochs, batch = cfg["dev_depth"], cfg["epochs"], cfg["batch"]
    torch.manual_seed(SEED)
    model = cross_encoder(corpus.name, cfg["base"])
    positives = pairs_with_negatives(corpus, queries, train, cfg["negatives"])
    random.Random(SEED).shuffle(positives)
    examples = [(q, d, label) for q, doc, negatives in positives[:cfg["max_positives"]]
                for d, label in [(doc, 1.0)] + [(n, 0.0) for n in negatives]]
    dev_candidates = ranked(candidates)

    def score():
        model.eval()
        scores = pair_scores(model, queries, corpus.docs, dev_candidates, depth)
        return mean_ndcg(apply_rerank(dev_candidates, scores, depth), dev)

    out = CACHE / "models" / corpus.name / f"rerank-{cfg['base']}"
    history = [score()]
    model.save_pretrained(str(out))
    network, tokenizer = model.model, model.tokenizer
    optimizer = torch.optim.AdamW(network.parameters(), lr=cfg["lr"])
    for _ in range(epochs):
        network.train()
        random.Random(SEED + len(history)).shuffle(examples)
        for start in range(0, len(examples), batch):
            chunk = examples[start:start + batch]
            inputs = tokenizer([queries[q] for q, _, _ in chunk],
                               [corpus.docs[d] for _, d, _ in chunk], padding=True,
                               truncation=True,
                               max_length=CONFIG["finetune"]["train_max_length"],
                               return_tensors="pt").to(network.device)
            labels = torch.tensor([y for _, _, y in chunk], device=network.device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                network(**inputs).logits.squeeze(-1), labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        release_memory()
        history.append(score())
        if history[-1] > max(history[:-1]):
            model.save_pretrained(str(out))
    return {"train_pairs": len(examples), "dev_ndcg@10_by_epoch": history,
            "best_epoch": max(range(len(history)), key=history.__getitem__)}


