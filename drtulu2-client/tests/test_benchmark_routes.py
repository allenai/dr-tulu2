"""Exercise packaged datasets and their benchmark-specific scoring contracts."""

import json
import unittest
from unittest.mock import patch

from drtulu2.eval.benchmarks import DATA, QUESTIONS
from drtulu2.eval.browsecomp_judge import BrowseCompInstance
from drtulu2.eval.code_and_seal import HSCodeEvaluator, SealEvaluator
from drtulu2.task_identity import DatasetIdentity


class BenchmarkTests(unittest.TestCase):
    def test_question_files_cover_all_packaged_benchmarks(self):
        files = {path.relative_to(DATA).as_posix() for path in DATA.rglob("*.jsonl")}
        files.remove("browsecomp-plus-830-retrieval.jsonl")  # URL labels for the same 830 questions.
        self.assertEqual(set(QUESTIONS.values()), files)
        for name, path in QUESTIONS.items():
            with self.subTest(name=name):
                rows = [json.loads(line) for line in (DATA / path).read_text().splitlines() if line.strip()]
                DatasetIdentity(rows, require_ids=True)
                self.assertTrue(all(isinstance(row["question"], str) and row["question"].strip() for row in rows))

    def test_hscode_preserves_leading_zero_and_scores_prefixes(self):
        evaluator = HSCodeEvaluator(None)
        instance = BrowseCompInstance(id="test", question="Product", answer="0123456789")
        result = evaluator.evaluate(instance, r"Candidate 9876543210. Final: \boxed{0123.45.67.00}")
        self.assertEqual(result.judge_result["predicted"], "0123456700")
        summary = evaluator.aggregate([result])
        self.assertEqual(summary.details["acc_8"], 100)
        self.assertEqual(summary.details["acc_10"], 0)

    def test_seal_uses_three_way_judge(self):
        evaluator = SealEvaluator(None)
        instance = BrowseCompInstance(id="test", question="Question", answer="Gold")
        with patch.object(evaluator.client, "judge", return_value=("C", {"finish_reason": "stop"})) as judge:
            result = evaluator.evaluate(instance, "Attempt")
        self.assertIn("Gold", judge.call_args.args[0])
        self.assertIn("Attempt", judge.call_args.args[0])
        self.assertEqual(evaluator.aggregate([result]).details, {"C": 1})
