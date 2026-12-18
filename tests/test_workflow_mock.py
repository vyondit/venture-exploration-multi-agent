"""End-to-end tests for the Multi-Agent Workflow, HITL gate, and Mock-mode labeling."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from venture_explorer.hitl import run_interactive_decision_gate
from venture_explorer.llm import MockLLMClient
from venture_explorer.workflow import run_multi_agent_workflow

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = REPO_ROOT / "data" / "cases"
DECISIONS_DIR = REPO_ROOT / "data" / "decisions"


class TestMultiAgentWorkflowMock(unittest.TestCase):
    def test_contradictory_case_flags_contradictions_and_labels_mock(self) -> None:
        client = MockLLMClient()
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = run_multi_agent_workflow(
                case_dir=CASES_DIR / "case_02_contradictory_signals",
                client=client,
                output_root=Path(tmp),
                decision_file=DECISIONS_DIR / "case_02_decision.json",
            )
            ctx = artifacts.context
            self.assertEqual(ctx.execution_mode, "mock")
            self.assertGreaterEqual(len(ctx.hypotheses), 3)

            contradictions = [f for f in ctx.critique_findings if f.finding_type == "contradiction"]
            self.assertGreaterEqual(len(contradictions), 3)

            # Every cited quote must verify against the source documents
            refs = ctx.all_evidence_refs()
            self.assertGreater(len(refs), 0)
            self.assertTrue(all(r.verified is True for r in refs))

            # Human decision propagated to context, trace, and report
            self.assertIsNotNone(ctx.human_decision)
            assert ctx.human_decision is not None
            self.assertEqual(ctx.human_decision.action, "pivot_scope")

            report_text = artifacts.report_path.read_text(encoding="utf-8")
            self.assertIn("OFFLINE-/MOCK-MODUS — KEIN ECHTER LLM-LAUF", report_text)
            self.assertIn("pivot_scope", report_text)

            trace_lines = artifacts.trace_path.read_text(encoding="utf-8").strip().splitlines()
            events = [json.loads(line) for line in trace_lines]
            event_types = [e["event_type"] for e in events]
            self.assertIn("workflow_start", event_types)
            self.assertIn("human_decision", event_types)
            self.assertIn("citation_verification", event_types)
            self.assertIn("workflow_end", event_types)

    def test_incomplete_case_flags_missing_evidence(self) -> None:
        client = MockLLMClient()
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = run_multi_agent_workflow(
                case_dir=CASES_DIR / "case_03_incomplete_early",
                client=client,
                output_root=Path(tmp),
                decision_file=DECISIONS_DIR / "case_03_decision.json",
            )
            ctx = artifacts.context
            missing_findings = [f for f in ctx.critique_findings if f.finding_type == "missing_evidence"]
            self.assertGreaterEqual(len(missing_findings), 1)
            self.assertIsNotNone(ctx.final_synthesis)
            assert ctx.final_synthesis is not None
            self.assertGreaterEqual(len(ctx.final_synthesis.open_questions), 1)

    def test_interactive_decision_gate_collects_user_input(self) -> None:
        client = MockLLMClient()
        answers = iter(
            [
                "1",  # proceed_with_pilot
                "Pilot ist sinnvoll unter strengen EMV-Auflagen.",
                "EMV-Test, On-Premise-Check",
                "C1",
                "Test-Reviewer",
            ]
        )
        printed: list[str] = []

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = run_multi_agent_workflow(
                case_dir=CASES_DIR / "case_01_balanced_pilot",
                client=client,
                output_root=Path(tmp),
                decision_provider=lambda ctx: run_interactive_decision_gate(
                    ctx,
                    input_fn=lambda _prompt: next(answers),
                    output_fn=printed.append,
                ),
            )
            hd = artifacts.context.human_decision
            self.assertIsNotNone(hd)
            assert hd is not None
            self.assertEqual(hd.action, "proceed_with_pilot")
            self.assertEqual(hd.source, "interactive_cli")
            self.assertEqual(hd.reviewer, "Test-Reviewer")
            self.assertEqual(hd.accepted_finding_ids, ["C1"])
            self.assertIn("EMV-Test", hd.focus_areas)
            self.assertTrue(any("OFFLINE-MOCK-MODUS" in line for line in printed))


if __name__ == "__main__":
    unittest.main()
