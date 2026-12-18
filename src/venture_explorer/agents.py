"""Multi-agent roles (Analyst, Critic, Synthesis) and Single-Agent Baseline."""

from __future__ import annotations

import json
from typing import Any

from .context import (
    CritiqueFinding,
    EvidenceRef,
    FinalSynthesis,
    Hypothesis,
    SharedContext,
)
from .llm import LLMClient
from .tools import (
    detect_document_coverage_tool,
    list_documents_tool,
    verify_citations_tool,
)
from .tracing import TraceLogger


def _format_documents_for_prompt(context: SharedContext) -> str:
    blocks: list[str] = []
    for doc in context.documents:
        blocks.append(
            f"=== DOCUMENT {doc.doc_id} ({doc.filename} | {doc.doc_type}) ===\n"
            f"{doc.content.strip()}\n"
        )
    return "\n".join(blocks)


class AnalystAgent:
    """Extracts structured hypotheses with verbatim evidence references."""

    name = "analyst_agent"

    SYSTEM_PROMPT = (
        "Du bist ein Venture-Exploration-Analyst. Leite aus den synthetischen "
        "Eingabedokumenten pruefbare Hypothesen (value_proposition, feasibility, "
        "viability, adoption) ab. Jede Hypothese MUSS explizite Annahmen und "
        "woertliche Zitate (doc_id + quote) aus den Dokumenten enthalten. "
        "Erfinde keine Fakten. Antworte ausschliesslich als JSON-Objekt mit dem "
        "Schluessel 'hypotheses'."
    )

    def run(self, context: SharedContext, client: LLMClient, trace: TraceLogger) -> list[Hypothesis]:
        trace.log("agent_start", self.name, "Analyst startet Dokumentenanalyse.")

        doc_index = list_documents_tool(context)
        trace.log(
            "tool_call",
            self.name,
            f"list_documents_tool lieferte {len(doc_index)} Dokument(e).",
            {"tool": "list_documents_tool", "documents": doc_index},
        )

        user_prompt = (
            f"Venture: {context.venture_name}\n"
            f"Kontext: {context.case_summary}\n\n"
            f"{_format_documents_for_prompt(context)}\n"
            "Gib JSON im Format:\n"
            '{"hypotheses": [{"id": "H1", "category": "...", "statement": "...", '
            '"confidence": "low|medium|high", '
            '"evidence": [{"doc_id": "D1", "quote": "exaktes Zitat", "section_hint": "..."}], '
            '"assumptions": ["..."]}]}'
        )

        response = client.generate_json(
            step_name="analyst",
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context=context,
        )
        trace.log(
            "llm_call",
            self.name,
            f"Analyst LLM-Aufruf abgeschlossen ({response.mode}, {response.latency_ms} ms).",
            {
                "mode": response.mode,
                "provider": response.provider,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "warning": response.warning,
                "usage": response.usage,
            },
        )

        raw_hypotheses = response.data.get("hypotheses", [])
        hypotheses = [Hypothesis.from_dict(item) for item in raw_hypotheses]
        context.hypotheses = hypotheses

        all_refs = [ref for h in hypotheses for ref in h.evidence]
        verification = verify_citations_tool(context, all_refs)
        trace.log(
            "citation_verification",
            self.name,
            f"Quellenpruefung Analyst: {verification['verified']}/{verification['total']} Belege verifiziert.",
            verification,
        )

        trace.log(
            "agent_end",
            self.name,
            f"Analyst hat {len(hypotheses)} Hypothese(n) im SharedContext gespeichert.",
            {"hypothesis_ids": [h.id for h in hypotheses]},
        )
        return hypotheses


class CriticAgent:
    """Adversarially audits hypotheses for contradictions, missing evidence, and untested assumptions."""

    name = "critic_agent"

    SYSTEM_PROMPT = (
        "Du bist ein unabhaengiger Venture-Kritiker. Pruefe die Hypothesen des "
        "Analysten gegen alle Eingabedokumente. Identifiziere gezielt: "
        "(1) contradiction (Widersprueche zwischen Dokumenten oder Zahlen), "
        "(2) missing_evidence (fehlende Belege oder fehlende Dokumenttypen), "
        "(3) untested_assumption (ungepruefte Annahmen), (4) scope_risk. "
        "Zitiere Gegenbelege woertlich mit doc_id und formuliere fuer jeden Befund "
        "eine konkrete Prueffrage. Antworte als JSON-Objekt mit Schluessel 'findings'."
    )

    def run(self, context: SharedContext, client: LLMClient, trace: TraceLogger) -> list[CritiqueFinding]:
        trace.log("agent_start", self.name, "Kritiker startet Pruefung von Hypothesen und Beleglage.")

        coverage = detect_document_coverage_tool(context)
        trace.log(
            "tool_call",
            self.name,
            f"detect_document_coverage_tool: fehlende Kategorien = {coverage['missing_categories']}.",
            {"tool": "detect_document_coverage_tool", **coverage},
        )

        hypotheses_json = json.dumps([h.to_dict() for h in context.hypotheses], ensure_ascii=False, indent=2)
        user_prompt = (
            f"Venture: {context.venture_name}\n"
            f"Dokument-Abdeckung: {json.dumps(coverage, ensure_ascii=False)}\n\n"
            f"Hypothesen des Analysten:\n{hypotheses_json}\n\n"
            f"Eingabedokumente:\n{_format_documents_for_prompt(context)}\n"
            "Gib JSON im Format:\n"
            '{"findings": [{"id": "C1", "target_hypothesis_id": "H1|GLOBAL", '
            '"finding_type": "contradiction|missing_evidence|untested_assumption|scope_risk", '
            '"severity": "high|medium|low", "description": "...", '
            '"evidence": [{"doc_id": "D2", "quote": "exaktes Zitat", "section_hint": "..."}], '
            '"recommended_question": "..."}]}'
        )

        response = client.generate_json(
            step_name="critic",
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context=context,
        )
        trace.log(
            "llm_call",
            self.name,
            f"Kritiker LLM-Aufruf abgeschlossen ({response.mode}, {response.latency_ms} ms).",
            {
                "mode": response.mode,
                "provider": response.provider,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "warning": response.warning,
                "usage": response.usage,
            },
        )

        raw_findings = response.data.get("findings", [])
        findings = [CritiqueFinding.from_dict(item) for item in raw_findings]
        context.critique_findings = findings

        all_refs = [ref for f in findings for ref in f.evidence]
        verification = verify_citations_tool(context, all_refs)
        trace.log(
            "citation_verification",
            self.name,
            f"Quellenpruefung Kritiker: {verification['verified']}/{verification['total']} Belege verifiziert.",
            verification,
        )

        trace.log(
            "agent_end",
            self.name,
            f"Kritiker hat {len(findings)} Befund(e) im SharedContext gespeichert.",
            {
                "finding_ids": [f.id for f in findings],
                "contradictions": sum(1 for f in findings if f.finding_type == "contradiction"),
                "missing_evidence": sum(1 for f in findings if f.finding_type == "missing_evidence"),
            },
        )
        return findings


class SynthesisAgent:
    """Produces the final conclusion incorporating the human decision, open questions, and citations."""

    name = "synthesis_agent"

    SYSTEM_PROMPT = (
        "Du erstellst das Abschluss-Fazit nach dem menschlichen Entscheidungspunkt. "
        "Uebernimm die menschliche Entscheidung explizit, benenne ungeloeste Risiken, "
        "offene Fragen, naechste Validierungsschritte und verifizierte Quellenverweise. "
        "Uebertreibe nicht und verschleiere keine Evidenzluecken. Antworte als JSON."
    )

    def run(self, context: SharedContext, client: LLMClient, trace: TraceLogger) -> FinalSynthesis:
        trace.log("agent_start", self.name, "Synthese-Schritt startet nach menschlicher Entscheidung.")

        payload_summary = {
            "hypotheses": [h.to_dict() for h in context.hypotheses],
            "critique_findings": [c.to_dict() for c in context.critique_findings],
            "human_decision": context.human_decision.to_dict() if context.human_decision else None,
        }
        user_prompt = (
            f"Venture: {context.venture_name}\n"
            f"SharedContext:\n{json.dumps(payload_summary, ensure_ascii=False, indent=2)}\n\n"
            "Gib JSON im Format:\n"
            '{"decision_summary": "...", "recommendation": "...", '
            '"unresolved_risks": ["..."], "open_questions": ["..."], '
            '"next_experiments": ["..."], '
            '"citations": [{"doc_id": "D1", "quote": "exaktes Zitat", "section_hint": "..."}]}'
        )

        response = client.generate_json(
            step_name="synthesis",
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context=context,
        )
        trace.log(
            "llm_call",
            self.name,
            f"Synthese LLM-Aufruf abgeschlossen ({response.mode}, {response.latency_ms} ms).",
            {
                "mode": response.mode,
                "provider": response.provider,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "warning": response.warning,
                "usage": response.usage,
            },
        )

        synthesis = FinalSynthesis.from_dict(response.data)
        context.final_synthesis = synthesis

        verification = verify_citations_tool(context, synthesis.citations)
        trace.log(
            "citation_verification",
            self.name,
            f"Quellenpruefung Fazit: {verification['verified']}/{verification['total']} Belege verifiziert.",
            verification,
        )

        trace.log(
            "agent_end",
            self.name,
            "Abschluss-Fazit im SharedContext gespeichert.",
            {
                "open_questions_count": len(synthesis.open_questions),
                "citations_count": len(synthesis.citations),
            },
        )
        return synthesis


class SingleAgentBaseline:
    """Single-pass baseline without separate Critic role or HITL gate, for comparison."""

    name = "single_agent_baseline"

    SYSTEM_PROMPT = (
        "Du bist ein einzelner Venture-Assistent. Analysiere die Dokumente in einem "
        "einzigen Schritt, erstelle Hypothesen und ein kurzes Fazit mit Quellenverweisen. "
        "Antworte als JSON mit 'hypotheses', 'decision_summary', 'recommendation', "
        "'unresolved_risks', 'open_questions', 'next_experiments', 'citations'."
        " Jede Hypothese ist ein Objekt mit id, category, statement, confidence, evidence und assumptions. "
        "evidence und citations sind Listen von Objekten mit doc_id, quote und section_hint, keine Strings. "
        "doc_id stammt aus den Dokumenten; quote ist ein wortgetreues Zitat. Ohne Beleg eine leere Liste."
    )

    def run(self, context: SharedContext, client: LLMClient, trace: TraceLogger) -> SharedContext:
        trace.log("agent_start", self.name, "Ein-Agenten-Baseline startet (1 Schritt, ohne Kritiker/HITL).")

        user_prompt = (
            f"Venture: {context.venture_name}\n"
            f"Kontext: {context.case_summary}\n\n"
            f"{_format_documents_for_prompt(context)}"
        )

        response = client.generate_json(
            step_name="single_agent_baseline",
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            context=context,
        )
        trace.log(
            "llm_call",
            self.name,
            f"Baseline LLM-Aufruf abgeschlossen ({response.mode}, {response.latency_ms} ms).",
            {
                "mode": response.mode,
                "provider": response.provider,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "warning": response.warning,
                "usage": response.usage,
            },
        )

        data: dict[str, Any] = response.data
        context.hypotheses = [Hypothesis.from_dict(h) for h in data.get("hypotheses", [])]
        context.final_synthesis = FinalSynthesis(
            decision_summary=str(data.get("decision_summary", "")),
            recommendation=str(data.get("recommendation", "")),
            unresolved_risks=[str(x) for x in data.get("unresolved_risks", [])],
            open_questions=[str(x) for x in data.get("open_questions", [])],
            next_experiments=[str(x) for x in data.get("next_experiments", [])],
            citations=[EvidenceRef.from_dict(c) for c in data.get("citations", [])],
        )

        verification = verify_citations_tool(context, context.all_evidence_refs())
        trace.log(
            "citation_verification",
            self.name,
            f"Quellenpruefung Baseline: {verification['verified']}/{verification['total']} Belege verifiziert.",
            verification,
        )
        trace.log("agent_end", self.name, "Ein-Agenten-Baseline abgeschlossen.")
        return context
