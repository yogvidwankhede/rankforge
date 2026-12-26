# Evaluation protocol

Written before any run on the test splits of this version. Changes made after test results
are seen are listed under "Deviations", with the reason.

## Question
On BEIR retrieval tasks, which of these pays for its cost: a better dense encoder,
lexical-dense fusion, a cross-encoder reranker, or training on the target domain?

## Splits
| Dataset | Train | Dev (all selection happens here) | Test (reported once) |
|---|---|---|---|
| SciFact | BEIR train minus dev | every 5th query id of BEIR train | BEIR test |
| NFCorpus | BEIR train | BEIR dev | BEIR test |
| FiQA | BEIR train | BEIR dev | BEIR test |
| ArguAna, SciDocs, TREC-COVID | - | - | BEIR test |

Datasets without a dev split get configurations fixed by the mean dev nDCG@10 over SciFact,
NFCorpus and FiQA. Nothing is selected on any test split.

SciFact test is not untouched: version 1 of this repository reported BM25, MiniLM, RRF
hybrid and MiniLM reranking on it before this protocol was written.

## Selected on dev
- fusion: reciprocal rank fusion (k in 10, 60) against a min-max weighted sum (dense weight 0.1 to 0.9)
- rerank depth: 10, 30, 100
- fine-tuning: epoch, by dev nDCG@10. Epoch 0 (no training) is a candidate.

Fine-tuned models, fixed in advance: the MiniLM and bge-small encoders (in-batch contrastive
loss with one BM25 hard negative per pair, temperature 0.05, batch 32, AdamW 2e-5, 3 epochs)
and the ms-marco-MiniLM-L-6 reranker (binary cross-entropy, 4 BM25 negatives per positive,
batch 16, AdamW 1e-5, 3 epochs).

Training inputs are truncated to 256 tokens (`finetune.train_max_length`); scoring and test
runs use each model's own length. This was changed before any test run: at 512 tokens a
bge-small training step needed about 35 GB of GPU memory on the 36 GB machine and took
11-26 s, against 0.5 s at 256.

## Metrics
nDCG@10 (primary), Recall@100, MRR@10. Gains are the qrel grades. A query with no relevant
document is excluded. A document with the same id as the query is removed (ArguAna).

## Significance
Family: every (system, dataset) comparison against BM25 on test nDCG@10. Each gets a
two-sided paired randomization test (100,000 sign flips) and a Holm correction over the
whole family at 0.05. Intervals are 95% paired bootstrap, not corrected.

## Approximate search
Recall@10 of the index against exact inner-product search, with single-thread, one query
at a time latency. Index build time and size are reported.

## Deviations
- Added after the test results were seen: paired tests of each reranker against the hybrid
  list it reorders, and of each fine-tuned model against its untuned version
  (`results/secondary.json`). The planned family only compares against BM25 and cannot say
  whether reranking or fine-tuning helps. These get their own Holm correction and are
  exploratory.
- On NFCorpus and FiQA, dev kept the untrained weights (epoch 0), so the `@ft` rows there
  repeat the untuned rows. They stay in the planned family, which makes its correction
  slightly stricter.
