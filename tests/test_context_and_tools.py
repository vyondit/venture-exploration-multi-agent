"""Unit tests for SharedContext, document loading, search, and citation verification."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from venture_explorer.context import EvidenceRef, SharedContext, load_case
from venture_explorer.tools import (
    detect_document_coverage_tool,
    list_documents_tool,
    search_documents_tool,
    verify_citations_tool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = REPO_ROOT / "data" / "cases"


class TestContextAndTools(unittest.TestCase):
    def test_load_case_and_roundtrip_serialization(self) -> None:
        ctx = load_case(
            CASES_DIR / "case_01_balanced_pilot",
            run_id="test_run_01",
            execution_mode="mock",
            provider="offline-mock",
            model="heuristic-mock-v1",
        )
        self.assertEqual(ctx.case_id, "case_01_balanced_pilot")
        self.assertEqual(len(ctx.documents), 3)
        self.assertEqual(ctx.documents[0].doc_id, "D1")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "context.json"
            ctx.save_json(out_path)
            raw = out_path.read_text(encoding="utf-8")
            self.assertIn('"is_real_model_run": false', raw)
            restored = SharedContext.from_dict(ctx.to_dict())
            self.assertEqual(restored.case_id, ctx.case_id)
            self.assertEqual(len(restored.documents), 3)

    def test_verify_citations_detects_valid_and_hallucinated_quotes(self) -> None:
        ctx = load_case(
            CASES_DIR / "case_01_balanced_pilot",
            run_id="test_run_02",
            execution_mode="mock",
            provider="offline-mock",
            model="heuristic-mock-v1",
        )
        valid_ref = EvidenceRef(
            doc_id="D1",
            quote="Unsere jährlichen Leistungspreise für Strom-Lastspitzen lagen im Vorjahr bei rund 140.000 EUR.",
        )
        bad_quote_ref = EvidenceRef(
            doc_id="D1",
            quote="Dieses Zitat existiert garantiert nicht im Dokument.",
        )
        bad_doc_ref = EvidenceRef(
            doc_id="D99",
            quote="Irgendetwas",
        )

        result = verify_citations_tool(ctx, [valid_ref, bad_quote_ref, bad_doc_ref])
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["verified"], 1)
        self.assertEqual(result["failed"], 2)
        self.assertTrue(valid_ref.verified)
        self.assertFalse(bad_quote_ref.verified)
        self.assertFalse(bad_doc_ref.verified)

    def test_document_coverage_detects_incomplete_case(self) -> None:
        ctx = load_case(
            CASES_DIR / "case_03_incomplete_early",
            run_id="test_run_03",
            execution_mode="mock",
            provider="offline-mock",
            model="heuristic-mock-v1",
        )
        listed = list_documents_tool(ctx)
        self.assertEqual(len(listed), 1)

        coverage = detect_document_coverage_tool(ctx)
        self.assertEqual(coverage["document_count"], 1)
        self.assertIn("commercial_economics", coverage["missing_categories"])

    def test_search_documents_tool_returns_matching_quotes(self) -> None:
        ctx = load_case(
            CASES_DIR / "case_02_contradictory_signals",
            run_id="test_run_04",
            execution_mode="mock",
            provider="offline-mock",
            model="heuristic-mock-v1",
        )
        hits = search_documents_tool(ctx, ["35 %", "6 monaten"])
        self.assertGreaterEqual(len(hits), 2)
        doc_ids = {h["doc_id"] for h in hits}
        self.assertIn("D1", doc_ids)
        self.assertIn("D2", doc_ids)

    def test_string_evidence_is_preserved_unverified(self) -> None:
        from venture_explorer.context import Hypothesis

        ctx = load_case(CASES_DIR / "case_01_balanced_pilot", run_id="test_string", execution_mode="mock", provider="offline-mock", model="heuristic-mock-v1")
        hypothesis = Hypothesis.from_dict({"id": "H1", "category": "market", "statement": "test", "confidence": "low", "evidence": ["unstructured evidence"], "assumptions": []})
        ref = hypothesis.evidence[0]
        self.assertEqual(ref.doc_id, "")
        self.assertEqual(ref.quote, "unstructured evidence")
        self.assertFalse(ref.verified)
        result = verify_citations_tool(ctx, [ref])
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["verified"], 0)
        self.assertFalse(ref.verified)
        ctx.documents[0].doc_id = ""
        matching = EvidenceRef.from_dict(ctx.documents[0].content[:40])
        verify_citations_tool(ctx, [matching])
        self.assertFalse(matching.verified)

    def test_baseline_accepts_string_references(self) -> None:
        from venture_explorer.agents import SingleAgentBaseline
        from venture_explorer.llm import LLMResponse
        from venture_explorer.tracing import TraceLogger

        ctx = load_case(CASES_DIR / "case_01_balanced_pilot", run_id="test_baseline", execution_mode="mock", provider="offline-mock", model="heuristic-mock-v1")

        from unittest.mock import Mock
        client = Mock()
        client.generate_json.return_value = LLMResponse(data={"hypotheses": [{"id": "H1", "category": "market", "statement": "test", "confidence": "low", "evidence": [{"doc_id": ctx.documents[0].doc_id, "quote": ctx.documents[0].content[:40]}, "unnamed evidence"]}], "citations": ["unnamed citation"]}, raw_text="", mode="mock", provider="test", model="test", latency_ms=0)
        with tempfile.TemporaryDirectory() as tmp:
            result = SingleAgentBaseline().run(ctx, client, TraceLogger(Path(tmp) / "trace.jsonl", "test_baseline", "mock"))
        self.assertTrue(result.hypotheses[0].evidence[0].verified)
        self.assertFalse(result.hypotheses[0].evidence[1].verified)
        self.assertEqual(result.hypotheses[0].evidence[1].quote, "unnamed evidence")
        self.assertFalse(result.final_synthesis.citations[0].verified)
        self.assertEqual(result.final_synthesis.citations[0].quote, "unnamed citation")



if __name__ == "__main__":
    unittest.main()
