# rankforge

BM25, dense, hybrid and cross-encoder retrieval measured on the same queries of six BEIR
datasets, with significance tests, approximate-search curves and a small search API.

## Headline results

Test nDCG@10. "Hybrid" is BM25 fused with a dense encoder, with encoder and fusion weight
chosen on dev splits. "+ reranker" reorders its top 10 with `bge-reranker-base`. The last two
columns are differences with 95% paired bootstrap intervals.

| Dataset | Queries | BM25 | Hybrid | + reranker | Hybrid minus BM25 | Reranker minus hybrid |
|---|---|---|---|---|---|---|
| scifact | 300 | 0.659 | 0.780 | 0.751 | +0.121 (+0.089 to +0.153) | -0.028 (-0.049 to -0.008) |
| nfcorpus | 323 | 0.305 | 0.381 | 0.364 | +0.076 (+0.058 to +0.095) | -0.018 (-0.029 to -0.008) |
| fiqa | 648 | 0.231 | 0.417 | 0.392 | +0.186 (+0.163 to +0.210) | -0.025 (-0.038 to -0.012) |
| arguana | 1406 | 0.327 | 0.590 | 0.463 | +0.262 (+0.246 to +0.279) | -0.127 (-0.143 to -0.110) |
| scidocs | 1000 | 0.145 | 0.221 | 0.204 | +0.076 (+0.067 to +0.085) | -0.017 (-0.022 to -0.012) |
| trec-covid | 50 | 0.575 | 0.786 | 0.801 | +0.211 (+0.150 to +0.276) | +0.016 (-0.001 to +0.034) |

![Change in nDCG@10 from reranking, by dataset](docs/figures/rerank.svg)

- **The hybrid beats BM25 on all six datasets** (Holm-corrected p < 0.001 on each).
- **Reranking the hybrid list did not help.** Across three general-purpose rerankers and six
  datasets (18 comparisons), 10 were significantly worse and none significantly better, at
  several times the latency. These 18 tests were added after seeing test results, so read
  them as exploratory.
- **Fine-tuning helped on one dataset of three.** On SciFact it added about 0.06 nDCG@10 to
  both encoders. On NFCorpus and FiQA every fine-tuned epoch scored below the untrained model
  on dev, so the untrained weights were kept.
- **The hybrid is not always the best system.** On ArguAna the `bge-base` encoder alone
  scores higher (0.610 against 0.590), and on SciDocs the two are level (0.222 and 0.221).

All systems and metrics: [results/tables.md](results/tables.md). Method, error analysis and
limits: [docs/report.md](docs/report.md).

## Approximate search

171,332 TREC-COVID vectors, one query at a time on one thread. HNSW at `efSearch=64` keeps
0.994 of the exact top 10 at 0.17 ms, against 6.9 ms for exact search. IVF-PQ is about 22
times smaller than the flat index but tops out at 0.660 recall without rescoring.

![Recall against latency for HNSW, IVF and IVF-PQ](docs/figures/ann.svg)

## How it fits together

```mermaid
flowchart LR
    C[configs/default.json] --> D[BEIR data at pinned revisions]
    D --> B[BM25, own implementation]
    D --> E[dense encoders]
    B --> F[fusion]
    E --> F
    F --> R[cross-encoder rerankers]
    D -. train split .-> T[fine-tuning]
    T -.-> E
    T -.-> R
    R --> S[dev: choose fusion, depth, epoch]
    S --> X[test run, saved per query]
    X --> P[tests, tables, figures, error analysis]
    E --> A[FAISS recall and latency sweep]
```

## Quickstart

Check the code and rebuild every table and figure from the committed per-query results. No
model or dataset download, under a minute after install:

```bash
git clone https://github.com/yogvidwankhede/rankforge && cd rankforge
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-ci.txt
python -m unittest discover -s tests
python -m rankforge.report && python -m rankforge.figures
```

Run the experiments. This downloads datasets and models from Hugging Face (a few GB for all
six datasets and every model):

```bash
pip install -r requirements.txt
python -m rankforge.reproduce --datasets scifact   # one dataset
python -m rankforge.reproduce                      # everything
```

A rerun of five datasets from a fresh clone matched every compared train, dev, test and recall
number to within 1e-9 ([results/reproduction.json](results/reproduction.json)); SciFact, rerun
separately, matched test nDCG@10 to three decimals. These reruns used the same machine and
packages, and reused the datasets and models already on disk, with no new downloads. Timings
were not compared.

Serve one dataset and query it:

```bash
python -m rankforge.serve scifact --port 8000
```

```bash
curl -s localhost:8000/search -H 'content-type: application/json' -d '{"query": "vitamin D deficiency", "mode": "hybrid", "k": 3}'
```

Modes are `bm25`, `dense`, `hybrid` and `rerank`. The server uses `bge-small` and reciprocal
rank fusion by default, not the per-dataset selection in the tables. It binds to localhost and
has no authentication.

## Limits

- Six English BEIR datasets. SciFact test was already used by an earlier version of this repo.
- TREC-COVID has 50 queries, and its unjudged documents count as not relevant.
- Latency was measured once, on a shared Apple M4 Max laptop. Treat it as rough.
- Fine-tuning used one seed, and GPU training is not guaranteed to be bit-for-bit repeatable.
- No new method is proposed. This is a measurement study of standard ones.

## Where to go next

- [docs/report.md](docs/report.md): the full report
- [docs/research.md](docs/research.md): open questions, next experiments, how to extend the code
- [docs/protocol.md](docs/protocol.md): the evaluation protocol and deviations from it

## Licence and third-party terms
The code and documentation here are under [Apache-2.0](LICENSE). To cite, see
[CITATION.cff](CITATION.cff). That licence does not cover the datasets or models, which are not
included: the code downloads them from Hugging Face. The committed results hold query ids,
document ids and scores, not text.

Check the terms of each source before you use it. BEIR
[does not grant a licence to the datasets](https://github.com/beir-cellar/beir), and its
Hugging Face cards tag them `cc-by-sa-4.0`, which can be looser than the source's own terms:

| Dataset | Terms stated by the source (read 2026-12-27) |
|---|---|
| SciFact | [claims CC BY 4.0, abstracts ODC-By 1.0](https://github.com/allenai/scifact/blob/master/LICENSE.md) |
| NFCorpus | [free for academic purposes; other uses need permission checks](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) |
| FiQA | [task 2 data marked non-commercial only](https://sites.google.com/view/fiqa) |
| ArguAna | source terms not confirmed |
| SciDocs | [CC BY 4.0](https://github.com/allenai/scidocs/blob/master/LICENSE) |
| TREC-COVID (CORD-19) | [text and data mining only](https://github.com/allenai/cord19/blob/master/LICENSE) |

Model cards list `all-MiniLM-L6-v2` and both MS MARCO cross-encoders as Apache-2.0, and both
`bge` encoders, `bge-reranker-base` and `e5-small-v2` as MIT. The cross-encoders were trained
on MS MARCO, which has its own terms. Fine-tuned weights are not distributed.
