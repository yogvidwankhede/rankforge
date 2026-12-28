"""The README headline table and local links must match the repository."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


class Documents(unittest.TestCase):
    def test_headline_table_matches_results(self):
        planned = {(r["dataset"], r["system"]): r for r in load("summary.json")}
        extra = {(r["dataset"], r["system"]): r for r in load("secondary.json")}

        def change(r):
            return f"{r['delta']:+.3f} ({r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f})"

        readme = (ROOT / "README.md").read_text()
        for name in ("scifact", "nfcorpus", "fiqa", "arguana", "scidocs", "trec-covid"):
            queries = len(load(f"test/{name}.json")["query_ids"])
            cells = [name, str(queries)]
            cells += [f"{planned[name, s]['ndcg@10']:.3f}"
                      for s in ("bm25", "hybrid/selected", "rerank/bge-reranker")]
            cells += [change(planned[name, "hybrid/selected"]),
                      change(extra[name, "rerank/bge-reranker"])]
            self.assertIn("| " + " | ".join(cells) + " |", readme)

    def test_reranker_count(self):
        rows = [r for r in load("secondary.json")
                if r["against"] == "hybrid/selected" and not r["system"].endswith("@ft")]
        self.assertEqual(18, len(rows))
        self.assertEqual(10, sum(r["significant"] and r["delta"] < 0 for r in rows))
        self.assertEqual(0, sum(r["significant"] and r["delta"] > 0 for r in rows))

    def test_analysis_holds_ids_not_dataset_text(self):
        for path in (ROOT / "results" / "analysis").glob("*.json"):
            for groups in json.loads(path.read_text())["examples"].values():
                for row in groups["worst"] + groups["best"]:
                    self.assertEqual({"query_id", "delta", "top_document_id"}, set(row))

    def test_local_links_exist(self):
        for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
            for target in re.findall(r"\]\(([^)#]+)", page.read_text()):
                if not target.startswith("http"):
                    self.assertTrue((page.parent / target).exists(), f"{page.name}: {target}")


if __name__ == "__main__":
    unittest.main()
