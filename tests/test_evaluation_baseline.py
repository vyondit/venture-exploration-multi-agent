"""Tests for the evaluation suite comparing Multi-Agent vs. Single-Agent Baseline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from venture_explorer.evaluation import run_evaluation_suite
from venture_explorer.llm import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = REPO_ROOT / "data" / "cases"
DECISIONS_DIR = REPO_ROOT / "data" / "decisions"


class TestEvaluationBaseline(unittest.TestCase):
    def test_evaluation_compares_multi_agent_and_baseline_across_all_cases(self) -> None:
        client = MockLLMClient()
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_evaluation_suite(
                cases_dir=CASES_DIR,
                decisions_dir=DECISIONS_DIR,
                client=client,
                output_root=Path(tmp),
            )
            self.assertEqual(summary["execution_mode"], "mock")
            self.assertFalse(summary["is_real_model_run"])
            self.assertEqual(summary["cases_evaluated"], 3)
            # 3 cases x 2 workflows (multi_agent + single_agent_baseline)
            self.assertEqual(len(summary["metrics"]), 6)

            by_key = {(m["case_id"], m["workflow_type"]): m for m in summary["metrics"]}

            # Contradictory case: Multi-agent flags contradictions, baseline does not
            ma_c2 = by_key[("case_02_contradictory_signals", "multi_agent")]
            base_c2 = by_key[("case_02_contradictory_signals", "single_agent_baseline")]
            self.assertGreaterEqual(ma_c2["contradictions_flagged"], 3)
            self.assertEqual(base_c2["contradictions_flagged"], 0)
            self.assertTrue(ma_c2["human_decision_recorded"])
            self.assertFalse(base_c2["human_decision_recorded"])

            # Incomplete case: Multi-agent flags missing evidence, baseline does not
            ma_c3 = by_key[("case_03_incomplete_early", "multi_agent")]
            base_c3 = by_key[("case_03_incomplete_early", "single_agent_baseline")]
            self.assertGreaterEqual(ma_c3["missing_evidence_flagged"], 1)
            self.assertEqual(base_c3["missing_evidence_flagged"], 0)

            md_path = Path(summary["summary_md_path"])
            self.assertTrue(md_path.exists())
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("OFFLINE-/MOCK-EVALUATION — KEIN ECHTER LLM-LAUF", md_text)


if __name__ == "__main__":
    unittest.main()
