"""Human-in-the-Loop (HITL) decision gate for Venture Exploration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .context import HumanDecision, SharedContext

VALID_ACTIONS = (
    "proceed_with_pilot",
    "pivot_scope",
    "gather_more_evidence",
    "stop_venture",
)


def load_scripted_decision(path: Path) -> HumanDecision:
    """Load a pre-recorded human decision JSON file for reproducible runs/tests."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    action = str(raw.get("action", "")).strip()
    if action not in VALID_ACTIONS:
        raise ValueError(f"Ungueltige Entscheidung '{action}'. Erlaubt: {', '.join(VALID_ACTIONS)}")
    rationale = str(raw.get("rationale", "")).strip()
    if not rationale:
        raise ValueError("Scripted decision muss eine nicht-leere 'rationale' enthalten.")
    return HumanDecision(
        action=action,
        rationale=rationale,
        focus_areas=[str(x) for x in raw.get("focus_areas", [])],
        accepted_finding_ids=[str(x) for x in raw.get("accepted_finding_ids", [])],
        rejected_finding_ids=[str(x) for x in raw.get("rejected_finding_ids", [])],
        reviewer=str(raw.get("reviewer", "scripted_reviewer")),
        source="scripted_file",
    )


def run_interactive_decision_gate(
    context: SharedContext,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> HumanDecision:
    """Present hypotheses and critic findings in the CLI and collect a human decision."""
    output_fn("\n" + "=" * 72)
    if context.execution_mode == "mock":
        output_fn("[OFFLINE-MOCK-MODUS — KEIN ECHTER LLM-LAUF]")
    else:
        output_fn(f"[LIVE-MODELL-LAUF: {context.provider} / {context.model}]")
    output_fn(f"MENSCHLICHER ENTSCHEIDUNGSPUNKT — {context.venture_name} ({context.case_id})")
    output_fn("=" * 72)

    output_fn("\n--- Hypothesen (Analyst) ---")
    for h in context.hypotheses:
        output_fn(f"  {h.id} [{h.category}, Konfidenz={h.confidence}]: {h.statement}")
        for ev in h.evidence:
            flag = "OK" if ev.verified else "UNVERIFIZIERT"
            output_fn(f'      Beleg [{ev.doc_id}|{flag}]: "{ev.quote}"')

    output_fn("\n--- Kritik & Evidenzluecken (Kritiker) ---")
    if not context.critique_findings:
        output_fn("  (Keine Befunde)")
    for c in context.critique_findings:
        output_fn(
            f"  {c.id} [{c.finding_type} | {c.severity} | Bezug={c.target_hypothesis_id}]: "
            f"{c.description}"
        )
        if c.recommended_question:
            output_fn(f"      Prueffrage: {c.recommended_question}")

    output_fn("\nVerfuegbare Entscheidungen:")
    for idx, act in enumerate(VALID_ACTIONS, start=1):
        output_fn(f"  {idx}) {act}")

    chosen_action = ""
    while chosen_action not in VALID_ACTIONS:
        raw_choice = input_fn("\nEntscheidung waehlen (1-4 oder Name): ").strip()
        if raw_choice.isdigit() and 1 <= int(raw_choice) <= len(VALID_ACTIONS):
            chosen_action = VALID_ACTIONS[int(raw_choice) - 1]
        elif raw_choice in VALID_ACTIONS:
            chosen_action = raw_choice
        else:
            output_fn(f"Ungueltige Auswahl. Bitte 1-{len(VALID_ACTIONS)} oder einen gueltigen Namen eingeben.")

    rationale = ""
    while not rationale:
        rationale = input_fn("Begruendung (Pflichtfeld): ").strip()

    focus_raw = input_fn("Fokusbereiche fuer naechste Schritte (kommagetrennt, optional): ").strip()
    focus_areas = [x.strip() for x in focus_raw.split(",") if x.strip()]

    finding_ids = [c.id for c in context.critique_findings]
    accepted_default = ",".join(finding_ids)
    accepted_raw = input_fn(
        f"Akzeptierte Kritikpunkte (kommagetrennt, Enter fuer alle [{accepted_default}]): "
    ).strip()
    if accepted_raw:
        accepted_ids = [x.strip() for x in accepted_raw.split(",") if x.strip()]
    else:
        accepted_ids = list(finding_ids)
    rejected_ids = [fid for fid in finding_ids if fid not in accepted_ids]

    reviewer = input_fn("Reviewer-Name (optional, Standard 'human'): ").strip() or "human"

    return HumanDecision(
        action=chosen_action,
        rationale=rationale,
        focus_areas=focus_areas,
        accepted_finding_ids=accepted_ids,
        rejected_finding_ids=rejected_ids,
        reviewer=reviewer,
        source="interactive_cli",
    )
