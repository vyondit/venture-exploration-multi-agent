"""Structured evaluation comparing Multi-Agent Workflow vs. Single-Agent Baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from .context import HumanDecision, SharedContext
from .hitl import load_scripted_decision
from .llm import LLMClient
from .workflow import RunArtifacts, run_multi_agent_workflow, run_single_agent_baseline_workflow


@dataclass
class CaseMetrics:
    case_id: str
    workflow_type: str
    execution_mode: str
    hypotheses_count: int
    critic_findings_count: int
    contradictions_flagged: int
    missing_evidence_flagged: int
    untested_assumptions_flagged: int
    citations_total: int
    citations_verified: int
    citation_grounding_rate: float
    open_questions_count: int
    human_decision_recorded: bool
    human_action: str | None
    trace_events_count: int
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_metrics(artifacts: RunArtifacts) -> CaseMetrics:
    ctx = artifacts.context
    refs = ctx.all_evidence_refs()
    total_refs = len(refs)
    verified_refs = sum(1 for r in refs if r.verified is True)
    rate = round(verified_refs / total_refs, 4) if total_refs > 0 else 1.0

    return CaseMetrics(
        case_id=ctx.case_id,
        workflow_type=ctx.workflow_type,
        execution_mode=ctx.execution_mode,
        hypotheses_count=len(ctx.hypotheses),
        critic_findings_count=len(ctx.critique_findings),
        contradictions_flagged=sum(1 for f in ctx.critique_findings if f.finding_type == "contradiction"),
        missing_evidence_flagged=sum(1 for f in ctx.critique_findings if f.finding_type == "missing_evidence"),
        untested_assumptions_flagged=sum(
            1 for f in ctx.critique_findings if f.finding_type == "untested_assumption"
        ),
        citations_total=total_refs,
        citations_verified=verified_refs,
        citation_grounding_rate=rate,
        open_questions_count=len(ctx.final_synthesis.open_questions) if ctx.final_synthesis else 0,
        human_decision_recorded=ctx.human_decision is not None,
        human_action=ctx.human_decision.action if ctx.human_decision else None,
        trace_events_count=artifacts.trace_events_count,
        run_dir=str(artifacts.run_dir),
    )


def _find_decision_file(case_id: str, decisions_dir: Path | None) -> Path | None:
    if decisions_dir is None or not decisions_dir.exists():
        return None
    # Match e.g. case_01_balanced_pilot -> case_01_decision.json or <case_id>_decision.json
    direct = decisions_dir / f"{case_id}_decision.json"
    if direct.exists():
        return direct
    prefix = "_".join(case_id.split("_")[:2])
    short = decisions_dir / f"{prefix}_decision.json"
    if short.exists():
        return short
    return None


def _default_scripted_decision(context: SharedContext) -> HumanDecision:
    return HumanDecision(
        action="gather_more_evidence",
        rationale="Automatische Standard-Entscheidung im Evaluationslauf (kein Decision-File hinterlegt).",
        focus_areas=["Offene Kritiker-Fragen klaeren"],
        accepted_finding_ids=[f.id for f in context.critique_findings],
        rejected_finding_ids=[],
        reviewer="evaluation_default",
        source="scripted_file",
    )


def run_evaluation_suite(
    *,
    cases_dir: Path,
    decisions_dir: Path | None,
    client: LLMClient,
    output_root: Path,
) -> dict[str, Any]:
    """Run Multi-Agent and Single-Agent Baseline across all synthetic cases."""
    case_dirs = sorted(p for p in cases_dir.iterdir() if p.is_dir() and (p / "case.json").exists())
    if not case_dirs:
        raise FileNotFoundError(f"Keine gueltigen Testfaelle in {cases_dir} gefunden.")

    eval_dir = output_root / f"evaluation_{client.mode}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    results: list[CaseMetrics] = []
    for case_dir in case_dirs:
        manifest = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
        case_id = str(manifest["case_id"])
        decision_file = _find_decision_file(case_id, decisions_dir)

        if decision_file is not None:
            ma_artifacts = run_multi_agent_workflow(
                case_dir=case_dir,
                client=client,
                output_root=eval_dir,
                decision_file=decision_file,
            )
        else:
            ma_artifacts = run_multi_agent_workflow(
                case_dir=case_dir,
                client=client,
                output_root=eval_dir,
                decision_provider=_default_scripted_decision,
            )
        results.append(compute_metrics(ma_artifacts))

        base_artifacts = run_single_agent_baseline_workflow(
            case_dir=case_dir,
            client=client,
            output_root=eval_dir,
        )
        results.append(compute_metrics(base_artifacts))

    summary = {
        "execution_mode": client.mode,
        "is_real_model_run": client.mode == "live",
        "provider": client.provider,
        "model": client.model,
        "cases_evaluated": len(case_dirs),
        "metrics": [m.to_dict() for m in results],
    }

    json_path = eval_dir / "evaluation_summary.json"
    md_path = eval_dir / "evaluation_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_evaluation_markdown(summary), encoding="utf-8")
    summary["summary_json_path"] = str(json_path)
    summary["summary_md_path"] = str(md_path)
    return summary


def render_evaluation_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    if summary["execution_mode"] == "mock":
        lines.append(
            "> **HINWEIS: OFFLINE-/MOCK-EVALUATION — KEIN ECHTER LLM-LAUF.** "
            "Diese Kennzahlen pruefen Struktur, Workflow-Mechanik, Quellenpruefung und "
            "Rollenaufteilung — nicht die reale Sprachmodell-Qualitaet."
        )
        lines.append("")
    lines.append("# Evaluationsvergleich: Multi-Agent vs. Ein-Agenten-Baseline")
    lines.append("")
    lines.append(
        f"- **Modus**: `{summary['execution_mode']}` (`{summary['provider']}` / `{summary['model']}`)"
    )
    lines.append(f"- **Testfaelle**: {summary['cases_evaluated']}")
    lines.append("")
    lines.append(
        "| Testfall | Workflow | Hypothesen | Kritiker-Befunde | Widersprueche | "
        "Fehlende Belege | Zitate verifiziert | Offene Fragen | HITL | Trace-Events |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for m in summary["metrics"]:
        cite_str = f"{m['citations_verified']}/{m['citations_total']} ({int(m['citation_grounding_rate']*100)}%)"
        hitl_str = m["human_action"] if m["human_decision_recorded"] else "nein"
        lines.append(
            f"| `{m['case_id']}` | `{m['workflow_type']}` | {m['hypotheses_count']} | "
            f"{m['critic_findings_count']} | {m['contradictions_flagged']} | "
            f"{m['missing_evidence_flagged']} | {cite_str} | {m['open_questions_count']} | "
            f"`{hitl_str}` | {m['trace_events_count']} |"
        )
    lines.append("")
    return "\n".join(lines)
