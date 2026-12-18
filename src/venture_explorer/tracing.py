"""Structured JSONL trace logging and Markdown report rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .context import SharedContext, utc_now_iso


class TraceLogger:
    """Append-only JSONL logger for all agent, tool, LLM, and human steps."""

    def __init__(self, trace_path: Path, run_id: str, execution_mode: str) -> None:
        self.trace_path = trace_path
        self.run_id = run_id
        self.execution_mode = execution_mode
        self.step_counter = 0
        self.events: list[dict[str, Any]] = []
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        event_type: str,
        actor: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.step_counter += 1
        event = {
            "step": self.step_counter,
            "timestamp_utc": utc_now_iso(),
            "run_id": self.run_id,
            "execution_mode": self.execution_mode,
            "event_type": event_type,
            "actor": actor,
            "summary": summary,
            "payload": payload or {},
        }
        self.events.append(event)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event


def render_markdown_report(context: SharedContext) -> str:
    """Render a transparent, citation-backed Markdown report from SharedContext."""
    lines: list[str] = []
    if context.execution_mode == "mock":
        lines.append(
            "> **HINWEIS: OFFLINE-/MOCK-MODUS — KEIN ECHTER LLM-LAUF.** "
            "Die folgenden Ausgaben wurden deterministisch/heuristisch erzeugt und "
            "duerfen nicht als reale Modellqualitaet interpretiert werden."
        )
        lines.append("")
    else:
        lines.append(
            f"> **LIVE-MODELL-LAUF** (`{context.provider}` / `{context.model}`)."
        )
        lines.append("")

    lines.append(f"# Venture-Exploration-Bericht: {context.venture_name}")
    lines.append("")
    lines.append(f"- **Run-ID**: `{context.run_id}`")
    lines.append(f"- **Testfall**: `{context.case_id}`")
    lines.append(f"- **Workflow**: `{context.workflow_type}`")
    lines.append(f"- **Modus**: `{context.execution_mode}` (`{context.provider}` / `{context.model}`)")
    lines.append(f"- **Erstellt (UTC)**: `{context.created_at_utc}`")
    lines.append("")

    lines.append("## 1. Eingabedokumente (Synthetisch)")
    for doc in context.documents:
        lines.append(f"- **`{doc.doc_id}`** — {doc.title} (`{doc.filename}`, Typ: {doc.doc_type})")
    lines.append("")

    lines.append("## 2. Hypothesen (Analyst)")
    if not context.hypotheses:
        lines.append("_Keine Hypothesen generiert._")
    for h in context.hypotheses:
        lines.append(f"### {h.id} [{h.category}] (Konfidenz: `{h.confidence}`)")
        lines.append(f"{h.statement}")
        if h.assumptions:
            lines.append("- **Annahmen**: " + "; ".join(h.assumptions))
        if h.evidence:
            lines.append("- **Belege**:")
            for ev in h.evidence:
                status = "verifiziert" if ev.verified else ("nicht verifiziert" if ev.verified is False else "ungeprueft")
                lines.append(f'  - `{ev.doc_id}` ({status}): "{ev.quote}"')
        else:
            lines.append("- **Belege**: _Keine direkten Belege angegeben._")
        lines.append("")

    lines.append("## 3. Kritik, Widersprueche & Evidenzluecken (Kritiker)")
    if not context.critique_findings:
        lines.append("_Keine separaten Kritiker-Befunde vorhanden._")
    for c in context.critique_findings:
        lines.append(
            f"### {c.id} [{c.finding_type} | Schweregrad: `{c.severity}` | Bezug: `{c.target_hypothesis_id}`]"
        )
        lines.append(f"{c.description}")
        if c.evidence:
            lines.append("- **Gegen-/Kontextbelege**:")
            for ev in c.evidence:
                status = "verifiziert" if ev.verified else ("nicht verifiziert" if ev.verified is False else "ungeprueft")
                lines.append(f'  - `{ev.doc_id}` ({status}): "{ev.quote}"')
        if c.recommended_question:
            lines.append(f"- **Offene Prueffrage**: {c.recommended_question}")
        lines.append("")

    lines.append("## 4. Menschliche Entscheidung (Human-in-the-Loop)")
    if context.human_decision is None:
        lines.append("_Kein Human-in-the-Loop-Entscheidungspunkt ausgefuehrt._")
    else:
        hd = context.human_decision
        lines.append(f"- **Entscheidung**: `{hd.action}`")
        lines.append(f"- **Begruendung**: {hd.rationale}")
        lines.append(f"- **Quelle**: `{hd.source}` (Reviewer: `{hd.reviewer}`, Zeit: `{hd.timestamp_utc}`)")
        if hd.focus_areas:
            lines.append("- **Fokusbereiche**: " + "; ".join(hd.focus_areas))
        if hd.accepted_finding_ids:
            lines.append("- **Akzeptierte Kritikpunkte**: " + ", ".join(hd.accepted_finding_ids))
        if hd.rejected_finding_ids:
            lines.append("- **Verworfene Kritikpunkte**: " + ", ".join(hd.rejected_finding_ids))
    lines.append("")

    lines.append("## 5. Fazit, Offene Fragen & Quellenverweise")
    if context.final_synthesis is None:
        lines.append("_Kein Fazit erzeugt._")
    else:
        fs = context.final_synthesis
        lines.append(f"**Entscheidungszusammenfassung**: {fs.decision_summary}")
        lines.append("")
        lines.append(f"**Empfehlung**: {fs.recommendation}")
        lines.append("")
        if fs.unresolved_risks:
            lines.append("### Ungeloeste Risiken")
            for r in fs.unresolved_risks:
                lines.append(f"- {r}")
            lines.append("")
        if fs.open_questions:
            lines.append("### Offene Fragen")
            for q in fs.open_questions:
                lines.append(f"- {q}")
            lines.append("")
        if fs.next_experiments:
            lines.append("### Naechste Validierungsschritte")
            for n in fs.next_experiments:
                lines.append(f"- {n}")
            lines.append("")
        if fs.citations:
            lines.append("### Quellenverweise")
            for ev in fs.citations:
                status = "verifiziert" if ev.verified else ("nicht verifiziert" if ev.verified is False else "ungeprueft")
                lines.append(f'- `{ev.doc_id}` ({status}): "{ev.quote}"')
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
