# rankforge

Lexical, dense, hybrid and reranked retrieval compared on the same queries, with intervals.
BM25 is implemented here; the encoder is all-MiniLM-L6-v2 and the reranker ms-marco-MiniLM-L-6-v2;
fusion is reciprocal rank fusion.

## Results
SciFact (BEIR) test split: 300 queries, 5,183 documents, Apple M4 Max.

| System | nDCG@10 | Recall@100 | nDCG@10 minus BM25, 95% CI | p50 latency |
|---|---|---|---|---|
| BM25 | 0.659 | 0.889 | - | 5 ms |
| Dense | 0.648 | 0.925 | -0.049 to +0.029 | 5 ms |
| Hybrid | 0.693 | 0.954 | +0.010 to +0.057 | 10 ms |
| Hybrid + rerank | 0.684 | 0.954 | -0.004 to +0.057 | 84 ms |

**Finding.** Hybrid fusion beat BM25; adding a general-purpose reranker did not improve on it
and cost about 8x the latency. The reranker was trained on web search, not scientific claims.

The table above is from version 1 (commit 262fdb9). The multi-dataset study that replaces it
follows [docs/protocol.md](docs/protocol.md) and is configured in `configs/default.json`:

    pip install -r requirements.txt
    python -m rankforge.reproduce

## Limits
One dataset. Exact dense search, so no approximate-index trade-off is measured.
