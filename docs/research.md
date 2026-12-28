# Research guide

## Set up an experiment
1. Copy `configs/default.json`, change what you want, and set `results_dir` to a new folder.
2. Run it: `RANKFORGE_CONFIG=configs/mine.json python -m rankforge.reproduce`.
3. Choose settings on dev only. `--dry-run` prints the stages.

To check a run against the published numbers:
`python -m rankforge.compare <your results_dir> <datasets...>` (timings are ignored).

Each run records the git commit, seed and package versions. Keep the tree clean when running so
the recorded commit is the code that ran. Delete `data/embeddings/` if you change a model
revision or prefix, because cached vectors are keyed by model name only.

## Open questions, with the next experiment for each
These are gaps in this study. No claim is made that they are unstudied elsewhere.

| Question | Next experiment | How to run it |
|---|---|---|
| Why did fine-tuning hurt on NFCorpus and FiQA? | Score the training queries before and after training to separate overfitting from a training bug; then vary one of learning rate, negatives per positive, or graded-label threshold. | Change `finetune` in a config; add a train-split score to `rankforge/finetune.py`. |
| Are BM25 negatives false negatives? | Skip the top few BM25 hits when sampling, or filter with a second model, and compare dev scores. | `pairs_with_negatives` in `rankforge/finetune.py`. |
| Would blending scores rescue the reranker? | Add a dev-selected weight between fused and reranker scores. | `reorder` in `rankforge/rerank.py`, `dev` in `rankforge/run.py`. |
| Is the ArguAna loss a stance problem? | Label a sample of promoted documents as same-side or counter, or try an instruction-following reranker. | `results/runs/arguana.json.gz`, `results/analysis/arguana.json`. |
| Does approximate search cost ranking quality? | Fuse with HNSW and IVF-PQ candidates and report nDCG@10, with and without exact rescoring. | `rankforge/ann.py`, then `fuse` in `rankforge/pipeline.py`. |
| Is HNSW's lead stable? | Use a larger query sample and repeat the timing on an idle machine. | `python -m rankforge.ann_bench fiqa bge-base` |
| Can a query decide whether to rerank? | Predict the sign of the reranking change from score margins on dev. | Per-query scores in `results/test/`. |

## Extension points
- **Dataset:** add an entry under `datasets` with pinned revisions; `dev` is `"split"`,
  `"carve:N"` or `null`.
- **Encoder or reranker:** add an entry under `encoders` or `rerankers` in the config.
- **Fusion rule:** add it to `FUSIONS` handling in `rankforge/pipeline.py`.
- **Index type:** add it to `sweep` in `rankforge/ann.py`.
- **Comparison:** `secondary_pairs` in `rankforge/report.py`. Declare it in the protocol first.
