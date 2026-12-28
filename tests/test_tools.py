import importlib.util
import unittest

from rankforge.analyze import overlap, terciles, win_tie_loss
from rankforge.compare import differences, mean_changes
from rankforge.report import render, significance
from rankforge.reproduce import stages
from rankforge.serve import Engine, create_app


def engine():
    docs = {"a": "alpha", "b": "beta", "c": "gamma"}
    return Engine(docs, lambda q: ["a", "b"], lambda q: ["b", "c"],
                  lambda q, ids: {d: {"a": 1, "b": 0, "c": 2}[d] for d in ids}, depth=2)


class Serving(unittest.TestCase):
    def test_modes(self):
        ids = lambda mode: [r["id"] for r in engine().search("q", mode)]
        self.assertEqual(["a", "b"], ids("bm25"))
        self.assertEqual(["b", "c"], ids("dense"))
        self.assertEqual(["b", "a", "c"], ids("hybrid"))
        self.assertEqual(["a", "b", "c"], ids("rerank"))

    @unittest.skipUnless(importlib.util.find_spec("fastapi")
                         and importlib.util.find_spec("httpx"), "fastapi not installed")
    def test_http(self):
        from fastapi.testclient import TestClient

        client = TestClient(create_app(engine()))
        self.assertEqual(3, client.get("/health").json()["documents"])
        response = client.post("/search", json={"query": "q", "k": 1})
        self.assertEqual("b", response.json()["results"][0]["id"])
        self.assertEqual(422, client.post("/search", json={"query": "q", "mode": "x"}).status_code)


class Analysis(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(0.5, overlap("red fox", ["a fox", "nothing"]))
        self.assertEqual(["high", "low", "mid"], terciles([3, 1, 2]))
        self.assertEqual({"wins": 1, "ties": 1, "losses": 0}, win_tie_loss([1, 1], [0, 1]))


class Report(unittest.TestCase):
    def test_significant_difference_is_starred(self):
        metrics = lambda v: {"ndcg@10": v, "recall@100": v, "mrr@10": v}
        result = {"dataset": "scifact", "systems": {"bm25": metrics([0.0] * 20),
                                                    "better": metrics([1.0] * 20),
                                                    "same": metrics([0.0] * 20)}}
        rows = significance([result], n_perm=2000)
        self.assertEqual([None, True, False], [r.get("significant") for r in rows])
        self.assertIn("1.000*", render(rows, ["scifact"], {}))


class Compare(unittest.TestCase):
    def test_counts_changes_and_ignores_timings(self):
        old = {"a": [1.0, 2.0], "p50_ms": 1, "environment": {"commit": "x"}, "k": "v"}
        new = {"a": [1.0, 2.5], "p50_ms": 9, "environment": {"commit": "y"}, "k": "v"}
        self.assertEqual({"values": 3, "differ": 1, "largest_difference": 0.5},
                         differences(old, new))

    def test_mean_changes_lists_only_moved_metrics(self):
        old = {"systems": {"s": {"ndcg@10": [0, 1], "mrr@10": [1, 1]}}}
        new = {"systems": {"s": {"ndcg@10": [1, 1], "mrr@10": [1, 1]}}}
        rows = mean_changes(old, new)
        self.assertEqual([("ndcg@10", 0.5, 1)],
                         [(r["metric"], r["published"], r["rerun"]) for r in rows])


class Reproduce(unittest.TestCase):
    def test_selection_runs_before_any_test_stage(self):
        order = [" ".join(s) for s in stages(["scifact", "trec-covid"])]
        self.assertLess(order.index("run dev scifact"), order.index("run select"))
        self.assertLess(order.index("run select"), order.index("run test scifact"))
        self.assertNotIn("run train trec-covid", order)
        self.assertEqual(["report", "figures"], order[-2:])


if __name__ == "__main__":
    unittest.main()
