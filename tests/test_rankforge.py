import importlib.util
import unittest

import numpy as np

from rankforge.bm25 import BM25
from rankforge.data import carve, drop_self, qrel_dict
from rankforge.dense import top_k
from rankforge.metrics import mrr, ndcg, recall, rrf, weighted
from rankforge.rerank import reorder
from rankforge.select import choose
from rankforge.stats import bootstrap_ci, holm, randomization_p


class Ranking(unittest.TestCase):
    def test_bm25_prefers_matching_and_rarer_terms(self):
        index = BM25({"a": "cats sit", "b": "cats purr loudly", "c": "dogs bark"})
        self.assertEqual("b", index.search("cats purr")[0])
        self.assertNotIn("c", index.search("cats"))
        self.assertEqual([], index.search("zebra"))

    def test_bm25_breaks_ties_by_id_even_at_the_cutoff(self):
        index = BM25({d: "same words" for d in ["d", "b", "a", "c"]})
        self.assertEqual(["a", "b"], index.search("same", k=2))

    def test_metrics(self):
        self.assertEqual(1.0, ndcg(["a", "b"], {"a": 1}))
        self.assertAlmostEqual(0.6309, ndcg(["b", "a"], {"a": 1}), places=4)
        self.assertEqual(0.5, recall(["a", "x"], {"a": 1, "b": 1}))
        self.assertEqual(0.5, mrr(["x", "a"], {"a": 2}))

    def test_rrf_rewards_agreement(self):
        self.assertEqual("b", rrf([["a", "b"], ["b", "c"]])[0])

    def test_weighted_fusion_endpoints_and_missing_side(self):
        a, b = [("x", 9.0), ("y", 1.0)], [("y", 0.9), ("x", 0.1)]
        self.assertEqual("x", weighted(a, b, 0.0)[0])
        self.assertEqual("y", weighted(a, b, 1.0)[0])
        self.assertEqual(["y", "x"], weighted([], b, 0.5))

    def test_exact_dense_search(self):
        matrix = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
        self.assertEqual(["p", "r"],
                         [d for d, _ in top_k(matrix, "pqr", np.array([1, 0]), k=2)])

    def test_rerank_reorders_only_the_head(self):
        scores = {"a": 0.1, "b": 0.9}
        self.assertEqual(["b", "a", "c"], reorder(["a", "b", "c"], scores, 2))


class Selection(unittest.TestCase):
    def test_pooled_choice_ignores_finetuned_models(self):
        table = {"encoders": {"minilm": 0.5, "bge-small": 0.6, "minilm@ft": 0.9},
                 "fusion": {e: {"rrf:60": 0.5, "weighted:0.3": 0.7}
                            for e in ["minilm", "bge-small", "minilm@ft"]},
                 "rerank": {"minilm-l6": {"10": 0.7, "30": 0.6},
                            "minilm-l6@ft": {"10": 0.1, "30": 0.2}}}
        chosen = choose({"x": table, "y": table})
        self.assertEqual("minilm@ft", chosen["x"]["encoder"])
        self.assertEqual("bge-small", chosen["pooled"]["encoder"])
        self.assertEqual({"minilm-l6": 10}, chosen["pooled"]["depth"])
        self.assertEqual("weighted:0.3", chosen["pooled"]["fusion"])


class Splits(unittest.TestCase):
    def test_carved_dev_is_disjoint_and_deterministic(self):
        qrels = {str(i): {"d": 1} for i in range(20)}
        train, dev = carve(qrels)
        self.assertEqual(set(), set(train) & set(dev))
        self.assertEqual(set(qrels), set(train) | set(dev))
        self.assertEqual(4, len(dev))
        self.assertEqual((train, dev), carve(dict(reversed(qrels.items()))))

    def test_queries_without_relevant_documents_are_dropped(self):
        rows = [{"query-id": 1, "corpus-id": "a", "score": 0},
                {"query-id": 2, "corpus-id": "a", "score": 2}]
        self.assertEqual({"2": {"a": 2}}, qrel_dict(rows))

    def test_self_retrieval_is_removed(self):
        self.assertEqual([("b", 1.0)], drop_self("a", [("a", 2.0), ("b", 1.0)]))


class Significance(unittest.TestCase):
    def test_identical_systems(self):
        self.assertEqual((0.0, 0.0), bootstrap_ci([0.5, 1.0], [0.5, 1.0], n_boot=100))
        self.assertEqual(1.0, randomization_p([0.5, 1.0], [0.5, 1.0], n_perm=100))

    def test_randomization_matches_exact_value(self):
        # all signs equal: exactly 2 of the 2**5 assignments are as extreme
        self.assertAlmostEqual(2 / 32, randomization_p([1] * 5, [0] * 5), delta=0.005)

    def test_holm(self):
        self.assertEqual([0.03, 0.06, 0.06], [round(p, 6) for p in holm([0.01, 0.04, 0.03])])
        self.assertEqual([1.0, 1.0], holm([0.9, 0.8]))


@unittest.skipUnless(importlib.util.find_spec("faiss"), "faiss not installed")
class Ann(unittest.TestCase):
    def test_sweep_reports_exact_as_perfect(self):
        from rankforge.ann import sweep
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2000, 16)).astype(np.float32)
        points = sweep(x, x[:20])
        self.assertEqual(1.0, points[0]["recall@10"])
        self.assertTrue(all(0 <= p["recall@10"] <= 1 for p in points))


if __name__ == "__main__":
    unittest.main()
