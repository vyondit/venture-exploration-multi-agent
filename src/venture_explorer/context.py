"""Structured shared context models for the Venture Exploration workflow.

All agents (Analyst, Critic, Synthesis) and the Human-in-the-Loop decision gate
read from and write to a single versioned SharedContext object so every step,
evidence reference, and decision stays inspectable and serializable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SourceDocument:
    doc_id: str
    title: str
    filename: str
    content: str
    doc_type: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceDocument:
        return cls(**data)


@dataclass
class EvidenceRef:
    doc_id: str
    quote: str
    section_hint: str = ""
    verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | str) -> EvidenceRef:
        if isinstance(data, str):
            return cls(doc_id="", quote=data, verified=False)
        return cls(
            doc_id=str(data.get("doc_id", "")),
            quote=str(data.get("quote", "")),
            section_hint=str(data.get("section_hint", "")),
            verified=data.get("verified"),
        )


@dataclass
class Hypothesis:
    id: str
    category: str
    statement: str
    confidence: str
    evidence: list[EvidenceRef] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "statement": self.statement,
            "confidence": self.confidence,
            "evidence": [e.to_dict() for e in self.evidence],
            "assumptions": list(self.assumptions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Hypothesis:
        return cls(
            id=str(data.get("id", "")),
            category=str(data.get("category", "general")),
            statement=str(data.get("statement", "")),
            confidence=str(data.get("confidence", "low")),
            evidence=[EvidenceRef.from_dict(e) for e in data.get("evidence", [])],
            assumptions=[str(a) for a in data.get("assumptions", [])],
        )


@dataclass
class CritiqueFinding:
    id: str
    target_hypothesis_id: str
    finding_type: str  # contradiction | missing_evidence | untested_assumption | scope_risk
    severity: str  # high | medium | low
    description: str
    evidence: list[EvidenceRef] = field(default_factory=list)
    recommended_question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "target_hypothesis_id": self.target_hypothesis_id,
            "finding_type": self.finding_type,
            "severity": self.severity,
            "description": self.description,
            "evidence": [e.to_dict() for e in self.evidence],
            "recommended_question": self.recommended_question,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CritiqueFinding:
        return cls(
            id=str(data.get("id", "")),
            target_hypothesis_id=str(data.get("target_hypothesis_id", "GLOBAL")),
            finding_type=str(data.get("finding_type", "untested_assumption")),
            severity=str(data.get("severity", "medium")),
            description=str(data.get("description", "")),
            evidence=[EvidenceRef.from_dict(e) for e in data.get("evidence", [])],
            recommended_question=str(data.get("recommended_question", "")),
        )


@dataclass
class HumanDecision:
    action: str  # proceed_with_pilot | pivot_scope | gather_more_evidence | stop_venture
    rationale: str
    focus_areas: list[str] = field(default_factory=list)
    accepted_finding_ids: list[str] = field(default_factory=list)
    rejected_finding_ids: list[str] = field(default_factory=list)
    reviewer: str = "human"
    source: str = "interactive_cli"  # interactive_cli | scripted_file
    timestamp_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HumanDecision:
        return cls(
            action=str(data["action"]),
            rationale=str(data["rationale"]),
            focus_areas=[str(x) for x in data.get("focus_areas", [])],
            accepted_finding_ids=[str(x) for x in data.get("accepted_finding_ids", [])],
            rejected_finding_ids=[str(x) for x in data.get("rejected_finding_ids", [])],
            reviewer=str(data.get("reviewer", "human")),
            source=str(data.get("source", "interactive_cli")),
            timestamp_utc=str(data.get("timestamp_utc") or utc_now_iso()),
        )


@dataclass
class FinalSynthesis:
    decision_summary: str
    recommendation: str
    unresolved_risks: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    next_experiments: list[str] = field(default_factory=list)
    citations: list[EvidenceRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_summary": self.decision_summary,
            "recommendation": self.recommendation,
            "unresolved_risks": list(self.unresolved_risks),
            "open_questions": list(self.open_questions),
            "next_experiments": list(self.next_experiments),
            "citations": [c.to_dict() for c in self.citations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FinalSynthesis:
        return cls(
            decision_summary=str(data.get("decision_summary", "")),
            recommendation=str(data.get("recommendation", "")),
            unresolved_risks=[str(r) for r in data.get("unresolved_risks", [])],
            open_questions=[str(q) for q in data.get("open_questions", [])],
            next_experiments=[str(n) for n in data.get("next_experiments", [])],
            citations=[EvidenceRef.from_dict(c) for c in data.get("citations", [])],
        )


@dataclass
class SharedContext:
    run_id: str
    case_id: str
    venture_name: str
    case_summary: str
    execution_mode: str  # "live" | "mock"
    provider: str
    model: str
    workflow_type: str = "multi_agent"  # "multi_agent" | "single_agent_baseline"
    created_at_utc: str = field(default_factory=utc_now_iso)
    documents: list[SourceDocument] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    critique_findings: list[CritiqueFinding] = field(default_factory=list)
    human_decision: HumanDecision | None = None
    final_synthesis: FinalSynthesis | None = None
    notes: list[str] = field(default_factory=list)

    def get_document(self, doc_id: str) -> SourceDocument | None:
        for doc in self.documents:
            if doc.doc_id == doc_id:
                return doc
        return None

    def all_evidence_refs(self) -> list[EvidenceRef]:
        refs: list[EvidenceRef] = []
        for h in self.hypotheses:
            refs.extend(h.evidence)
        for c in self.critique_findings:
            refs.extend(c.evidence)
        if self.final_synthesis:
            refs.extend(self.final_synthesis.citations)
        return refs

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "case_id": self.case_id,
            "venture_name": self.venture_name,
            "case_summary": self.case_summary,
            "execution_mode": self.execution_mode,
            "is_real_model_run": self.execution_mode == "live",
            "provider": self.provider,
            "model": self.model,
            "workflow_type": self.workflow_type,
            "created_at_utc": self.created_at_utc,
            "documents": [d.to_dict() for d in self.documents],
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "critique_findings": [c.to_dict() for c in self.critique_findings],
            "human_decision": self.human_decision.to_dict() if self.human_decision else None,
            "final_synthesis": self.final_synthesis.to_dict() if self.final_synthesis else None,
            "notes": list(self.notes),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SharedContext:
        return cls(
            run_id=str(data["run_id"]),
            case_id=str(data["case_id"]),
            venture_name=str(data["venture_name"]),
            case_summary=str(data.get("case_summary", "")),
            execution_mode=str(data["execution_mode"]),
            provider=str(data.get("provider", "unknown")),
            model=str(data.get("model", "unknown")),
            workflow_type=str(data.get("workflow_type", "multi_agent")),
            created_at_utc=str(data.get("created_at_utc") or utc_now_iso()),
            documents=[SourceDocument.from_dict(d) for d in data.get("documents", [])],
            hypotheses=[Hypothesis.from_dict(h) for h in data.get("hypotheses", [])],
            critique_findings=[CritiqueFinding.from_dict(c) for c in data.get("critique_findings", [])],
            human_decision=(
                HumanDecision.from_dict(data["human_decision"])
                if data.get("human_decision")
                else None
            ),
            final_synthesis=(
                FinalSynthesis.from_dict(data["final_synthesis"])
                if data.get("final_synthesis")
                else None
            ),
            notes=[str(n) for n in data.get("notes", [])],
        )


def _extract_doc_type(content: str) -> str:
    for line in content.splitlines():
        cleaned = line.strip()
        if cleaned.lower().startswith("- **dokument-typ**:"):
            return cleaned.split(":", 1)[1].strip()
    return "unknown"


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("# "):
            return cleaned[2:].strip()
    return fallback


def load_case(
    case_dir: Path,
    *,
    run_id: str,
    execution_mode: str,
    provider: str,
    model: str,
    workflow_type: str = "multi_agent",
) -> SharedContext:
    """Load a synthetic venture exploration case directory into a SharedContext."""
    manifest_path = case_dir / "case.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Case manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents: list[SourceDocument] = []
    for idx, filename in enumerate(manifest.get("documents", []), start=1):
        doc_path = case_dir / filename
        if not doc_path.exists():
            raise FileNotFoundError(f"Document listed in case.json not found: {doc_path}")
        raw = doc_path.read_text(encoding="utf-8")
        doc_id = f"D{idx}"
        documents.append(
            SourceDocument(
                doc_id=doc_id,
                title=_extract_title(raw, filename),
                filename=filename,
                content=raw,
                doc_type=_extract_doc_type(raw),
            )
        )

    return SharedContext(
        run_id=run_id,
        case_id=str(manifest["case_id"]),
        venture_name=str(manifest["venture_name"]),
        case_summary=str(manifest.get("summary", "")),
        execution_mode=execution_mode,
        provider=provider,
        model=model,
        workflow_type=workflow_type,
        documents=documents,
    )
