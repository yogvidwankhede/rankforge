# Which retrieval components pay for their cost on six BEIR datasets?

## Question and design
Four additions to BM25 are compared: a better dense encoder, lexical-dense fusion, a
cross-encoder reranker, and fine-tuning on the target domain. The
[protocol](protocol.md) was written before the test runs of this study; departures from it are
listed at its end.

| Dataset | Documents | Train/dev used | Test queries |
|---|---|---|---|
| SciFact | 5,183 | yes | 300 |
| NFCorpus | 3,633 | yes | 323 |
| FiQA | 57,638 | yes | 648 |
| ArguAna | 8,674 | no | 1,406 |
| SciDocs | 25,657 | no | 1,000 |
| TREC-COVID | 171,332 | no | 50 |

- **Lexical:** BM25 (k1 = 0.9, b = 0.4), implemented in `rankforge/bm25.py`.
- **Encoders:** `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `e5-small-v2`, `bge-base-en-v1.5`.
- **Fusion:** reciprocal rank fusion or a min-max weighted sum, chosen on dev.
- **Rerankers:** `ms-marco-MiniLM-L-6-v2`, `ms-marco-MiniLM-L-12-v2`, `bge-reranker-base`.
- **Selection:** on dev only. Datasets without a dev split use the mean dev choice over
  SciFact, NFCorpus and FiQA ([results/selected.json](../results/selected.json)).

Every dataset and model revision is pinned in `configs/default.json`. Per-query scores are in
`results/test/` and the top 20 documents per system and query in `results/runs/`.

### Reproduction
All six datasets have been rerun once from a fresh clone on the same machine with the same
installed packages. SciFact (`python -m rankforge.reproduce --datasets scifact`, fine-tuning
included) gave the same test nDCG@10 to three decimals for all 13 systems. For the other five,
every compared number in the train, dev and test results, and the TREC-COVID recall sweep,
matched the published files to within 1e-9
([results/reproduction.json](../results/reproduction.json)). Embeddings and fine-tuned models
were rebuilt; raw datasets and pretrained models came from the local Hugging Face cache, so this
does not test downloading them again. Pooled settings used the committed SciFact dev scores.
Timings were not compared, and nothing was run on other hardware.

## Results
Full tables, including Recall@100, MRR@10, latency and every test against BM25, are in
[results/tables.md](../results/tables.md).

### Encoders
`bge-base` has the highest untuned dense nDCG@10 on five of six datasets; on TREC-COVID
`bge-small` is level with it (0.772 and 0.770). `all-MiniLM-L6-v2`, the encoder of version 1,
scores below BM25 on SciFact (0.648 against 0.659) and TREC-COVID (0.471 against 0.575);
neither difference survives correction. So "dense is no better than BM25 on SciFact" was a
property of that encoder, not of dense retrieval.

### Fusion
The selected hybrid beats BM25 on every dataset. It has a higher point estimate than every
single dense encoder on four datasets, but not on ArguAna (0.590 against 0.610 for
`bge-base`) or SciDocs (0.221 against 0.222). Hybrid against dense was not tested for
significance. All three dev splits chose a weighted sum over reciprocal rank fusion.

### Reranking
![Change in nDCG@10 from reranking](figures/rerank.svg)

Dev chose a rerank depth of 10, the smallest value offered, for every reranker on every
dataset: deeper reranking was worse on dev throughout. On test, 10 of 18 comparisons with the
untrained rerankers are significantly worse than the hybrid list they reorder, and none is
significantly better. The largest loss is on ArguAna (-0.127 for `bge-reranker-base`), a task
that asks for counter-arguments. A plausible reason is that a reranker trained to find
answering passages prefers same-side text, but this was not tested.

The reranker replaces the fused order of the top 10 with its own scores. Every reranked
system is still significantly better than BM25, so the conclusion depends on the baseline:
reranking a BM25 list would look much better than reranking a strong hybrid. Median latency on
SciFact rises from 4.6 ms (hybrid) to 28 ms with MiniLM-L6 and 124 ms with `bge-reranker-base`.

### Fine-tuning
| SciFact test nDCG@10 | Untrained | Fine-tuned | Difference, 95% CI |
|---|---|---|---|
| MiniLM encoder | 0.648 | 0.708 | +0.060 (+0.038 to +0.081) |
| bge-small encoder | 0.708 | 0.765 | +0.058 (+0.035 to +0.081) |
| MiniLM-L6 reranker | 0.736 | 0.772 | +0.035 (+0.020 to +0.052) |

SciFact has 733 training pairs after holding out dev. The fine-tuned reranker is still not
better than the hybrid list it reorders (-0.008, -0.028 to +0.012).

On NFCorpus and FiQA, training made dev nDCG@10 worse at every epoch
(`results/train/`): for the reranker it fell from 0.332 to 0.214 on NFCorpus and from 0.390 to
0.313 on FiQA after three epochs. The cause was not diagnosed. Candidates are weak relevance
labels, unjudged BM25 hits used as negatives that are in fact relevant, and training settings
chosen without tuning.

### Approximate search
![Recall against latency](figures/ann.svg)

On 171,332 `bge-base` vectors, HNSW reaches 0.994 of the exact top 10 at 0.17 ms
(`efSearch=64`), IVF reaches 0.968 at 0.42 ms (`nprobe=64`), and IVF-PQ saturates at 0.660. The
PQ index is 24 MB against 526 MB flat; HNSW is 573 MB and took 23 s to build. Recall here means
agreement with exact search, over only 50 queries. The effect on nDCG@10 was not measured.

## Error analysis
Per-dataset files are in `results/analysis/`: win/tie/loss counts, change by query term
overlap and query length, and the ids of the best and worst queries (dataset text is not
committed).

- **Where fusion helps.** On SciFact the gain over BM25 is +0.278 on the third of queries
  sharing the fewest words with their relevant documents and +0.005 on the third sharing the
  most. ArguAna (+0.347 and +0.155) and TREC-COVID (+0.310 and +0.136) show the same pattern,
  weaker. NFCorpus and SciDocs do not show it clearly.
- **Where reranking hurts.** On ArguAna the `bge-reranker-base` loss is concentrated on
  high-overlap queries (-0.240 against -0.004 on low overlap). SciFact shows the opposite, so
  there is no single rule.
- **What nothing solves.** No system puts a relevant document in the top 10 for 219 of 1,000
  SciDocs queries, 112 of 648 on FiQA, 57 of 323 on NFCorpus, 72 of 1,406 on ArguAna, 10 of
  300 on SciFact and none on TREC-COVID.

## Statistics
The planned family compares every system on every dataset with BM25: two-sided paired
randomization tests with 100,000 sign flips and a Holm correction at 0.05. Reranker-against-
hybrid and fine-tuned-against-untuned tests are a separate, post hoc family
(`results/secondary.json`). Intervals are paired bootstrap intervals and are not corrected.

## Limitations
- English only, six datasets; the three without a dev split inherit settings from three others.
- SciFact test results were seen in version 1 of the repository.
- TREC-COVID has 50 queries and pooled judgments: unjudged documents count as not relevant,
  which can penalize systems unlike those that built the pool.
- The grids are small. The selected rerank depth is at the edge of its grid, and score
  blending between reranker and hybrid was not tried.
- Training inputs are cut at 256 tokens to fit in memory. One seed, no learning-rate search.
- It was not checked whether any pretrained model saw these datasets during pretraining.
- Latency and ANN timings come from one run on a shared laptop.
