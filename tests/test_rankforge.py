import unittest

from rankforge.bm25 import BM25
from rankforge.metrics import ndcg, paired_ci, recall, rrf


class RankTests(unittest.TestCase):
    def test_bm25_prefers_matching_and_rarer_terms(self):
        index = BM25({"a": "cats sit", "b": "cats purr loudly", "c": "dogs bark"})
        self.assertEqual("b", index.search("cats purr")[0])
        self.assertNotIn("c", index.search("cats"))

    def test_ndcg_and_recall(self):
        self.assertEqual(1.0, ndcg(["a", "b"], {"a": 1}))
        self.assertAlmostEqual(0.6309, ndcg(["b", "a"], {"a": 1}), places=4)
        self.assertEqual(0.5, recall(["a", "x"], {"a": 1, "b": 1}))

    def test_rrf_rewards_agreement(self):
        self.assertEqual("b", rrf([["a", "b"], ["b", "c"]])[0])

    def test_paired_ci_of_identical_systems_is_zero(self):
        self.assertEqual((0.0, 0.0), paired_ci([0.5, 1.0], [0.5, 1.0], n_boot=100))


if __name__ == "__main__":
    unittest.main()
