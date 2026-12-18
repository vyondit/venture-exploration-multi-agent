"""Command-line interface for the Venture Exploration Multi-Agent prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .evaluation import run_evaluation_suite
from .llm import LLMConfigurationError, LLMRequestError, build_llm_client
from .workflow import run_multi_agent_workflow, run_single_agent_baseline_workflow


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="venture-explorer",
        description=(
            "Fokussiertes Python-CLI fuer Multi-Agent Venture Exploration "
            "(Analyst, Kritiker, Human-in-the-Loop, Synthese, Logging & Baseline-Vergleich)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-cases
    p_list = sub.add_parser("list-cases", help="Zeigt verfuegbare synthetische Testfaelle an.")
    p_list.add_argument("--cases-dir", type=Path, default=Path("data/cases"))

    # run
    p_run = sub.add_parser("run", help="Fuehrt einen einzelnen Testfall aus.")
    p_run.add_argument("--case", type=Path, required=True, help="Pfad zum Testfall-Ordner (enthaelt case.json).")
    p_run.add_argument(
        "--mode",
        choices=["mock", "live"],
        default="mock",
        help="'mock' fuer klar gekennzeichneten Offline-Modus, 'live' fuer echte OpenAI-kompatible API.",
    )
    p_run.add_argument(
        "--workflow",
        choices=["multi", "baseline"],
        default="multi",
        help="'multi' fuer Analyst+Kritiker+HITL+Synthese, 'baseline' fuer Ein-Agenten-Baseline.",
    )
    p_run.add_argument(
        "--decision-file",
        type=Path,
        default=None,
        help="Optionales JSON-File fuer reproduzierbare HITL-Entscheidung statt interaktiver Abfrage.",
    )
    p_run.add_argument("--output-dir", type=Path, default=Path("runs"))
    p_run.add_argument("--model", type=str, default=None, help="Optionaler Modellname (nur im Live-Modus).")
    p_run.add_argument("--base-url", type=str, default=None, help="Optionale API Base-URL (nur im Live-Modus).")

    # evaluate
    p_eval = sub.add_parser(
        "evaluate",
        help="Fuehrt alle synthetischen Testfaelle im Multi-Agent- und Baseline-Modus aus und vergleicht sie.",
    )
    p_eval.add_argument("--cases-dir", type=Path, default=Path("data/cases"))
    p_eval.add_argument("--decisions-dir", type=Path, default=Path("data/decisions"))
    p_eval.add_argument("--mode", choices=["mock", "live"], default="mock")
    p_eval.add_argument("--output-dir", type=Path, default=Path("runs"))
    p_eval.add_argument("--model", type=str, default=None)
    p_eval.add_argument("--base-url", type=str, default=None)

    return parser


def _cmd_list_cases(cases_dir: Path) -> int:
    if not cases_dir.exists():
        print(f"Fehler: Ordner nicht gefunden: {cases_dir}", file=sys.stderr)
        return 1
    found = sorted(p for p in cases_dir.iterdir() if p.is_dir() and (p / "case.json").exists())
    if not found:
        print(f"Keine Testfaelle in {cases_dir} gefunden.")
        return 0
    for case_dir in found:
        manifest = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
        print(
            f"- {manifest['case_id']} ({len(manifest.get('documents', []))} Dokumente): "
            f"{manifest.get('summary', '')}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-cases":
        return _cmd_list_cases(args.cases_dir)

    try:
        client = build_llm_client(args.mode, base_url=args.base_url, model=args.model)
    except LLMConfigurationError as exc:
        print(f"[KONFIGURATIONSFEHLER] {exc}", file=sys.stderr)
        return 2

    if client.mode == "mock":
        print("=" * 72)
        print("HINWEIS: OFFLINE-/MOCK-MODUS AKTIV — KEIN ECHTER LLM-LAUF.")
        print("=" * 72)

    try:
        if args.command == "run":
            if args.workflow == "multi":
                artifacts = run_multi_agent_workflow(
                    case_dir=args.case,
                    client=client,
                    output_root=args.output_dir,
                    decision_file=args.decision_file,
                )
            else:
                artifacts = run_single_agent_baseline_workflow(
                    case_dir=args.case,
                    client=client,
                    output_root=args.output_dir,
                )
            print(f"\nLauf abgeschlossen ({artifacts.context.workflow_type} | Modus: {artifacts.context.execution_mode}).")
            print(f"- Bericht:  {artifacts.report_path}")
            print(f"- Kontext:  {artifacts.context_path}")
            print(f"- Trace:    {artifacts.trace_path} ({artifacts.trace_events_count} Events)")
            return 0

        if args.command == "evaluate":
            summary = run_evaluation_suite(
                cases_dir=args.cases_dir,
                decisions_dir=args.decisions_dir,
                client=client,
                output_root=args.output_dir,
            )
            print(f"\nEvaluation abgeschlossen (Modus: {summary['execution_mode']}).")
            print(f"- Markdown-Uebersicht: {summary['summary_md_path']}")
            print(f"- JSON-Daten:          {summary['summary_json_path']}")
            return 0
    except (FileNotFoundError, ValueError, LLMRequestError) as exc:
        print(f"[FEHLER] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
