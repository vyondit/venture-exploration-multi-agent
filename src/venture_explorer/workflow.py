"""Workflow orchestration for Multi-Agent Exploration and Single-Agent Baseline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .agents import AnalystAgent, CriticAgent, SingleAgentBaseline, SynthesisAgent
from .context import HumanDecision, SharedContext, load_case
from .hitl import load_scripted_decision, run_interactive_decision_gate
from .llm import LLMClient
from .tracing import TraceLogger, render_markdown_report


@dataclass
class RunArtifacts:
    run_dir: Path
    context_path: Path
    trace_path: Path
    report_path: Path
    context: SharedContext
    trace_events_count: int


def _make_run_id(case_id: str, workflow_type: str, mode: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{case_id}_{workflow_type}_{mode}"


def run_multi_agent_workflow(
    *,
    case_dir: Path,
    client: LLMClient,
    output_root: Path,
    decision_file: Path | None = None,
    decision_provider: Callable[[SharedContext], HumanDecision] | None = None,
) -> RunArtifacts:
    """Execute Analyst -> Critic -> Human Decision Gate -> Synthesis with full tracing."""
    run_id = _make_run_id(case_dir.name, "multi_agent", client.mode)
    run_dir = output_root / run_id
    trace_path = run_dir / "trace.jsonl"
    context_path = run_dir / "context.json"
    report_path = run_dir / "report.md"

    context = load_case(
        case_dir,
        run_id=run_id,
        execution_mode=client.mode,
        provider=client.provider,
        model=client.model,
        workflow_type="multi_agent",
    )
    trace = TraceLogger(trace_path=trace_path, run_id=run_id, execution_mode=client.mode)
    trace.log(
        "workflow_start",
        "orchestrator",
        f"Starte Multi-Agent-Workflow fuer '{context.case_id}' im Modus '{client.mode}'.",
        {
            "case_id": context.case_id,
            "document_count": len(context.documents),
            "provider": client.provider,
            "model": client.model,
            "is_real_model_run": client.mode == "live",
        },
    )

    AnalystAgent().run(context, client, trace)
    CriticAgent().run(context, client, trace)

    # Human-in-the-Loop Decision Gate
    if decision_provider is not None:
        human_decision = decision_provider(context)
    elif decision_file is not None:
        human_decision = load_scripted_decision(decision_file)
    else:
        human_decision = run_interactive_decision_gate(context)

    context.human_decision = human_decision
    trace.log(
        "human_decision",
        human_decision.reviewer,
        f"Menschliche Entscheidung erfasst: {human_decision.action} ({human_decision.source}).",
        human_decision.to_dict(),
    )

    SynthesisAgent().run(context, client, trace)

    trace.log(
        "workflow_end",
        "orchestrator",
        "Multi-Agent-Workflow vollstaendig abgeschlossen.",
        {
            "hypotheses_count": len(context.hypotheses),
            "critique_findings_count": len(context.critique_findings),
            "human_action": context.human_decision.action if context.human_decision else None,
        },
    )

    context.save_json(context_path)
    report_path.write_text(render_markdown_report(context), encoding="utf-8")

    return RunArtifacts(
        run_dir=run_dir,
        context_path=context_path,
        trace_path=trace_path,
        report_path=report_path,
        context=context,
        trace_events_count=len(trace.events),
    )


def run_single_agent_baseline_workflow(
    *,
    case_dir: Path,
    client: LLMClient,
    output_root: Path,
) -> RunArtifacts:
    """Execute the single-agent baseline (no separate Critic, no HITL gate) for comparison."""
    run_id = _make_run_id(case_dir.name, "single_agent_baseline", client.mode)
    run_dir = output_root / run_id
    trace_path = run_dir / "trace.jsonl"
    context_path = run_dir / "context.json"
    report_path = run_dir / "report.md"

    context = load_case(
        case_dir,
        run_id=run_id,
        execution_mode=client.mode,
        provider=client.provider,
        model=client.model,
        workflow_type="single_agent_baseline",
    )
    trace = TraceLogger(trace_path=trace_path, run_id=run_id, execution_mode=client.mode)
    trace.log(
        "workflow_start",
        "orchestrator",
        f"Starte Ein-Agenten-Baseline fuer '{context.case_id}' im Modus '{client.mode}'.",
        {
            "case_id": context.case_id,
            "document_count": len(context.documents),
            "provider": client.provider,
            "model": client.model,
            "is_real_model_run": client.mode == "live",
        },
    )

    SingleAgentBaseline().run(context, client, trace)

    trace.log(
        "workflow_end",
        "orchestrator",
        "Ein-Agenten-Baseline abgeschlossen.",
        {"hypotheses_count": len(context.hypotheses)},
    )

    context.save_json(context_path)
    report_path.write_text(render_markdown_report(context), encoding="utf-8")

    return RunArtifacts(
        run_dir=run_dir,
        context_path=context_path,
        trace_path=trace_path,
        report_path=report_path,
        context=context,
        trace_events_count=len(trace.events),
    )
