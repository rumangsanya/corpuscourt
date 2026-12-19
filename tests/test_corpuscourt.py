import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpuscourt.bench import run_bench
from corpuscourt.core import (build_prompt, call_savant, pack_corpus,
                              parse_findings, score_against_expected,
                              verify_findings)

ROOT = Path(__file__).resolve().parents[1]


class TestPack(unittest.TestCase):
    def test_demo_pack_anchors_and_manifest(self):
        pack = pack_corpus(ROOT / "demo_corpus")
        self.assertEqual(len(pack.docs), 8)
        self.assertIn("[D001:L0002]", pack.text)
        self.assertTrue(pack.manifest()["fits_one_request"])

    def test_exact_duplicates_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.md").write_text("same\n")
            Path(d, "b.md").write_text("same\n")
            pack = pack_corpus(d)
            self.assertEqual(len(pack.docs), 1)
            self.assertEqual(pack.skipped_duplicates, ["b.md"])

    def test_over_budget_refuses_truncation(self):
        with self.assertRaises(ValueError):
            pack_corpus(ROOT / "demo_corpus", max_tokens=10)

    def test_prompt_demands_both_sides(self):
        prompt = build_prompt(pack_corpus(ROOT / "demo_corpus"))
        self.assertIn("side_a", prompt)
        self.assertIn("ENTIRE corpus", prompt)


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.pack = pack_corpus(ROOT / "demo_corpus")

    def test_true_finding_kept_hallucinated_rejected(self):
        doc = {"findings": [
            {"category": "numeric_drift", "severity": "major",
             "side_a": {"anchor": "D001:L0002",
                        "quote": "within 30 days of purchase"},
             "side_b": {"anchor": "D002:L0002",
                        "quote": "within two weeks of delivery"},
             "why": "30 days vs two weeks", "trust": "a"},
            {"category": "numeric_drift", "severity": "major",
             "side_a": {"anchor": "D099:L0001", "quote": "invented"},
             "side_b": {"anchor": "D001:L0002", "quote": "not on this line"},
             "why": "fake", "trust": "a"}]}
        check = verify_findings(self.pack.text, doc)
        self.assertEqual(len(check["verified"]), 1)
        self.assertEqual(len(check["rejected"]), 1)
        self.assertEqual(check["citation_precision"], 0.5)

    def test_parse_findings_tolerates_fences(self):
        doc = parse_findings('```json\n{"findings": []}\n```')
        self.assertEqual(doc["findings"], [])

    def test_empty_quote_and_same_anchor_rejected(self):
        doc = {"findings": [
            {"category": "numeric_drift", "severity": "major",
             "side_a": {"anchor": "D001:L0002", "quote": ""},
             "side_b": {"anchor": "D002:L0002", "quote": ""},
             "why": "empty", "trust": "a"},
            {"category": "numeric_drift", "severity": "major",
             "side_a": {"anchor": "D001:L0002", "quote": "within 30 days"},
             "side_b": {"anchor": "D001:L0002", "quote": "within 30 days"},
             "why": "same line", "trust": "a"}]}
        check = verify_findings(self.pack.text, doc)
        self.assertEqual(len(check["verified"]), 0)
        self.assertEqual(len(check["rejected"]), 2)

    def test_missing_repeal_absent_side(self):
        doc = {"findings": [
            {"category": "missing_repeal", "severity": "major",
             "side_a": {"anchor": "D008:L0003",
                        "quote": "replaces the 2024 Support Charter"},
             "side_b": {"anchor": "ABSENT", "quote": "2024 Support Charter"},
             "why": "no such document", "trust": "unresolvable"},
            {"category": "missing_repeal", "severity": "major",
             "side_a": {"anchor": "D008:L0003",
                        "quote": "replaces the 2024 Support Charter"},
             "side_b": {"anchor": "ABSENT", "quote": "Refund Policy"},
             "why": "but it exists", "trust": "unresolvable"}]}
        check = verify_findings(self.pack.text, doc)
        self.assertEqual(len(check["verified"]), 1)
        self.assertEqual(len(check["rejected"]), 1)

    def test_pack_ignores_vcs_and_vendor_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "real.md").write_text("policy\n")
            for sub in (".git", "node_modules", ".venv"):
                Path(d, sub).mkdir()
                Path(d, sub, "junk.md").write_text("junk\n")
            pack = pack_corpus(d)
            self.assertEqual([doc.path for doc in pack.docs], ["real.md"])

    def test_score_against_expected(self):
        expected = json.loads(
            (ROOT / "demo_corpus_expected.json").read_text())
        sample = json.loads(
            (ROOT / "demo-out" / "sample_findings_verified.json").read_text())
        result = score_against_expected(sample["verified"], expected)
        self.assertEqual(result["expected_count"], 8)
        self.assertGreaterEqual(result["found_count"], 5)
        self.assertAlmostEqual(
            result["recall"], result["found_count"] / 8)

    def test_call_savant_without_key_is_clear(self):
        import os
        old = os.environ.pop("SUBQ_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                call_savant("prompt", api_key="")
        finally:
            if old is not None:
                os.environ["SUBQ_API_KEY"] = old


class TestBench(unittest.TestCase):
    def test_bench_numbers(self):
        r = run_bench(200)
        self.assertEqual(r["pack_pair_coverage"], 1.0)
        self.assertEqual(r["verifier_kept_true"], 10)
        self.assertEqual(r["verifier_rejected_hallucinated"], 10)
        self.assertLess(r["keyword_retrieval_corecall"], 0.5)


if __name__ == "__main__":
    unittest.main()
