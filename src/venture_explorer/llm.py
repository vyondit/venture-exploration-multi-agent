"""Configurable LLM client abstraction: real OpenAI-compatible HTTP API + Offline Mock.

Design principles:
- Zero third-party dependencies (uses Python stdlib urllib.request).
- Real model mode requires explicit environment configuration (no hardcoded keys).
- Offline/Mock mode is always explicitly tagged (mode="mock") and emits a clear
  warning so mock runs are never confused with real LLM evaluations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from .context import SharedContext
from .tools import detect_document_coverage_tool, search_documents_tool


class LLMConfigurationError(RuntimeError):
    """Raised when live LLM mode is requested without required configuration."""


class LLMRequestError(RuntimeError):
    """Raised when a live LLM API request fails or returns invalid JSON."""


@dataclass
class LLMResponse:
    data: dict[str, Any]
    raw_text: str
    mode: str  # "live" | "mock"
    provider: str
    model: str
    latency_ms: int
    usage: dict[str, Any] | None = None
    warning: str | None = None


class LLMClient(ABC):
    mode: str
    provider: str
    model: str

    @abstractmethod
    def generate_json(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        context: SharedContext,
    ) -> LLMResponse:
        """Execute a structured JSON generation step."""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, handling optional fenced blocks."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise LLMRequestError(f"Model response is not valid JSON: {exc}") from exc
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise LLMRequestError("Model JSON response must be a JSON object.")
    return parsed


def _omits_temperature_for_model(model: str) -> bool:
    """Return True for models that only accept the default temperature (e.g. gpt-6-luna)."""
    normalized = model.strip().lower().rsplit("/", 1)[-1]
    return normalized == "gpt-6-luna" or normalized.startswith("gpt-6-luna-")


class OpenAICompatibleClient(LLMClient):
    """Configurable live client for any OpenAI-compatible /chat/completions endpoint.

    Environment variables:
    - VENTURE_LLM_API_KEY (required)
    - VENTURE_LLM_BASE_URL (default: https://api.openai.com/v1)
    - VENTURE_LLM_MODEL (default: gpt-4o-mini)
    - VENTURE_LLM_TIMEOUT_S (default: 45)

    Notes:
    - Sends ``temperature=0.2`` by default for OpenAI-compatible models/providers.
    - Omits ``temperature`` for ``gpt-6-luna`` (including dated or provider-prefixed
      variants), as Luna only supports the API default temperature (1).
    """

    mode = "live"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("VENTURE_LLM_API_KEY", "").strip()
        if not resolved_key:
            raise LLMConfigurationError(
                "Live-Modus erfordert die Umgebungsvariable VENTURE_LLM_API_KEY. "
                "Es wurden keine Zugangsdaten gefunden. Fuer lokale Tests ohne API-Zugang "
                "bitte explizit '--mode mock' verwenden."
            )
        self.api_key = resolved_key
        raw_base = base_url if base_url is not None else os.environ.get("VENTURE_LLM_BASE_URL", "https://api.openai.com/v1")
        self.base_url = raw_base.rstrip("/")
        self.model = model if model is not None else os.environ.get("VENTURE_LLM_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s if timeout_s is not None else float(os.environ.get("VENTURE_LLM_TIMEOUT_S", "45"))
        self.provider = f"openai-compatible ({self.base_url})"

    def generate_json(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        context: SharedContext,
    ) -> LLMResponse:
        del context  # Live client relies strictly on system_prompt + user_prompt.
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not _omits_temperature_for_model(self.model):
            payload["temperature"] = 0.2
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        started = time.monotonic()
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            err_detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise LLMRequestError(
                f"HTTP-Fehler {exc.code} bei Schritt '{step_name}' ({endpoint}): {err_detail}"
            ) from exc
        except urllib_error.URLError as exc:
            raise LLMRequestError(
                f"Netzwerkfehler bei Schritt '{step_name}' ({endpoint}): {exc.reason}"
            ) from exc
        latency_ms = int((time.monotonic() - started) * 1000)

        try:
            envelope = json.loads(raw_body)
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMRequestError(
                f"Unerwartetes Antwortformat bei Schritt '{step_name}': {exc}"
            ) from exc

        parsed = _extract_json_object(content)
        return LLMResponse(
            data=parsed,
            raw_text=content,
            mode="live",
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            usage=envelope.get("usage"),
            warning=None,
        )


class MockLLMClient(LLMClient):
    """Clearly labeled deterministic offline mock client.

    Inspects the actual SharedContext documents via lexical heuristics so every
    synthetic test case (balanced, contradictory, incomplete) produces grounded,
    distinct outputs without requiring API credentials or network access.
    """

    mode = "mock"
    provider = "offline-mock"
    model = "heuristic-mock-v1"
    MOCK_WARNING = "OFFLINE-MOCK-MODUS: Deterministische Heuristik, kein echter LLM-Lauf."

    def generate_json(
        self,
        *,
        step_name: str,
        system_prompt: str,
        user_prompt: str,
        context: SharedContext,
    ) -> LLMResponse:
        del system_prompt, user_prompt
        started = time.monotonic()
        if step_name == "analyst":
            data = self._mock_analyst(context)
        elif step_name == "critic":
            data = self._mock_critic(context)
        elif step_name == "synthesis":
            data = self._mock_synthesis(context)
        elif step_name == "single_agent_baseline":
            data = self._mock_single_agent_baseline(context)
        else:
            raise ValueError(f"Unknown mock step_name: {step_name}")

        raw_text = json.dumps(data, ensure_ascii=False, indent=2)
        latency_ms = int((time.monotonic() - started) * 1000)
        return LLMResponse(
            data=data,
            raw_text=raw_text,
            mode="mock",
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "note": "offline-mock"},
            warning=self.MOCK_WARNING,
        )

    def _mock_analyst(self, context: SharedContext) -> dict[str, Any]:
        hypotheses: list[dict[str, Any]] = []
        h_idx = 1

        # 1. Value Proposition / Customer Pain
        pain_hits = search_documents_tool(
            context,
            ["leistungspreise", "lastspitzen", "stromrechnung", "ersparnis", "nachrüstlösung", "fabriken"],
            max_matches=4,
        )
        if pain_hits:
            confidence = "medium" if len(context.documents) >= 2 else "low"
            hypotheses.append(
                {
                    "id": f"H{h_idx}",
                    "category": "value_proposition",
                    "statement": (
                        "Mittelstaendische Produktionsbetriebe haben relevanten Kostendruck durch "
                        "Strom-Lastspitzen und suchen eine risikoarme Peak-Shaving-Loesung."
                    ),
                    "confidence": confidence,
                    "evidence": [
                        {"doc_id": hit["doc_id"], "quote": hit["quote"], "section_hint": hit["filename"]}
                        for hit in pain_hits[:2]
                    ],
                    "assumptions": [
                        "Lastspitzen lassen sich betrieblich ohne Produktionsverlust glaetten.",
                        "Das beobachtete Muster gilt ueber Einzelfaelle hinaus.",
                    ],
                }
            )
            h_idx += 1

        # 2. Technical Feasibility & Deployment
        tech_hits = search_documents_tool(
            context,
            ["klappstromwandler", "edge-gateway", "cloud-plattform", "on-premise", "sensoren"],
            max_matches=4,
        )
        if tech_hits:
            confidence = "medium" if any("edge-gateway" in m["quote"].lower() for m in tech_hits) else "low"
            hypotheses.append(
                {
                    "id": f"H{h_idx}",
                    "category": "feasibility",
                    "statement": (
                        "Eine nicht-invasive Sensor- und Software-Architektur kann Lastspitzen "
                        "fruehzeitig erkennen, ohne direkt in die bestehende Maschinensteuerung einzugreifen."
                    ),
                    "confidence": confidence,
                    "evidence": [
                        {"doc_id": hit["doc_id"], "quote": hit["quote"], "section_hint": hit["filename"]}
                        for hit in tech_hits[:2]
                    ],
                    "assumptions": [
                        "Sensorik arbeitet im industriellen Umfeld (EMV) stabil.",
                        "Deployment passt zu den IT/OT-Freigabeprozessen der Werke.",
                    ],
                }
            )
            h_idx += 1

        # 3. Commercial Viability / Pricing
        econ_hits = search_documents_tool(
            context,
            ["arr", "budget", "hardwarekosten", "abo-modell", "lizenzpreis"],
            max_matches=4,
        )
        if econ_hits:
            has_numbers = any(re.search(r"\d+", m["quote"]) for m in econ_hits)
            hypotheses.append(
                {
                    "id": f"H{h_idx}",
                    "category": "viability",
                    "statement": (
                        "Das angestrebte Wiederkehr-Preismodell (ARR) koennte sich ueber die "
                        "erwartete Kundenersparnis wirtschaftlich tragen."
                    ),
                    "confidence": "medium" if has_numbers else "low",
                    "evidence": [
                        {"doc_id": hit["doc_id"], "quote": hit["quote"], "section_hint": hit["filename"]}
                        for hit in econ_hits[:2]
                    ],
                    "assumptions": [
                        "Kundenersparnis uebersteigt dauerhaft Lizenz- und Betriebskosten.",
                        "Laufende Support- und Wartungskosten bleiben beherrschbar.",
                    ],
                }
            )

        return {"hypotheses": hypotheses}

    def _mock_critic(self, context: SharedContext) -> dict[str, Any]:
        findings: list[dict[str, Any]] = []
        c_idx = 1

        # Check 1: Savings contradiction (e.g., 35% claim vs 8-12% audit)
        claim_35 = search_documents_tool(context, ["35 %"], max_matches=3)
        audit_8_12 = search_documents_tool(context, ["8 bis 12 %", "rechnerisch nicht erreichbar"], max_matches=3)
        if claim_35 and audit_8_12:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H1",
                    "finding_type": "contradiction",
                    "severity": "high",
                    "description": (
                        "Direkter Widerspruch bei der Einsparhoehe: Die Vertriebsnotiz verspricht "
                        "35 % Energiekostenersparnis, waehrend das Energie-Audit dies als rechnerisch "
                        "nicht erreichbar einstuft (realistisch 8 bis 12 %)."
                    ),
                    "evidence": [
                        {"doc_id": claim_35[0]["doc_id"], "quote": claim_35[0]["quote"], "section_hint": claim_35[0]["filename"]},
                        {"doc_id": audit_8_12[0]["doc_id"], "quote": audit_8_12[0]["quote"], "section_hint": audit_8_12[0]["filename"]},
                    ],
                    "recommended_question": (
                        "Auf welcher belastbaren Lastgang-Analyse basiert die tatsaechlich erzielbare "
                        "Einsparung pro Werk?"
                    ),
                }
            )
            c_idx += 1

        # Check 2: Cloud / IT-OT Security contradiction (e.g., 2 days vs 6 months / blocked)
        fast_cloud = search_documents_tool(context, ["2 tagen", "plug-and-play"], max_matches=2)
        blocked_cloud = search_documents_tool(context, ["6 monaten", "blockiert", "nis2"], max_matches=3)
        if fast_cloud and blocked_cloud:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H2",
                    "finding_type": "contradiction",
                    "severity": "high",
                    "description": (
                        "Direkter Widerspruch bei IT/OT-Integration: Vertrieb geht von 2 Tagen "
                        "Plug-and-Play-Cloud-Anbindung aus, waehrend die OT-Sicherheitspruefung eine "
                        "Blockade und mindestens 6 Monate Audit-Dauer feststellt."
                    ),
                    "evidence": [
                        {"doc_id": fast_cloud[0]["doc_id"], "quote": fast_cloud[0]["quote"], "section_hint": fast_cloud[0]["filename"]},
                        {"doc_id": blocked_cloud[0]["doc_id"], "quote": blocked_cloud[0]["quote"], "section_hint": blocked_cloud[0]["filename"]},
                    ],
                    "recommended_question": (
                        "Muss die Produktarchitektur von Beginn an als reine On-Premise-Loesung "
                        "ohne externe Cloud-Anbindung ausgelegt werden?"
                    ),
                }
            )
            c_idx += 1

        # Check 3: Pricing vs customer ROI contradiction (48.000 EUR ARR vs 24k-36k savings)
        price_48k = search_documents_tool(context, ["48.000 eur arr"], max_matches=3)
        if len(price_48k) >= 2:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H3",
                    "finding_type": "contradiction",
                    "severity": "high",
                    "description": (
                        "Wirtschaftlicher Widerspruch: Der angestrebte Preis von 48.000 EUR ARR "
                        "uebersteigt die im Energie-Audit ermittelte realistische Kundenersparnis "
                        "(24.000 bis 36.000 EUR/Jahr)."
                    ),
                    "evidence": [
                        {"doc_id": price_48k[0]["doc_id"], "quote": price_48k[0]["quote"], "section_hint": price_48k[0]["filename"]},
                        {"doc_id": price_48k[1]["doc_id"], "quote": price_48k[1]["quote"], "section_hint": price_48k[1]["filename"]},
                    ],
                    "recommended_question": (
                        "Bei welchem ARR-Preisniveau ergibt sich ein positiver Business Case fuer "
                        "Kunde und Anbieter?"
                    ),
                }
            )
            c_idx += 1

        # Check 4: Document coverage / missing evidence categories
        coverage = detect_document_coverage_tool(context)
        no_interview = search_documents_tool(context, ["keine kundeninterviews", "keine kosten- oder preisrechnung"], max_matches=2)
        if coverage["missing_categories"] or no_interview:
            missing_str = ", ".join(coverage["missing_categories"]) if coverage["missing_categories"] else "Primaerbelege"
            ev_list = [
                {"doc_id": hit["doc_id"], "quote": hit["quote"], "section_hint": hit["filename"]}
                for hit in no_interview[:1]
            ]
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "GLOBAL",
                    "finding_type": "missing_evidence",
                    "severity": "high",
                    "description": (
                        f"Unvollstaendige Beleglage: Es fehlen belastbare Dokumente fuer zentrale "
                        f"Pruefdimensionen ({missing_str}). Entscheidungen waeren aktuell rein spekulativ."
                    ),
                    "evidence": ev_list,
                    "recommended_question": (
                        "Welche minimalen Primaerbelege (Kundeninterviews, Technik-Check, grobe "
                        "Unit Economics) muessen vor einem naechsten Gate vorliegen?"
                    ),
                }
            )
            c_idx += 1

        # Check 5: Technical field validation gaps (EMC / simulated data)
        emc_hits = search_documents_tool(context, ["emv-störfestigkeit", "simulierten lastgängen"], max_matches=3)
        if emc_hits:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H2",
                    "finding_type": "missing_evidence",
                    "severity": "medium",
                    "description": (
                        "Technische Machbarkeit im Realbetrieb ist noch nicht belegt: Weder "
                        "EMV-Stoerfestigkeit noch Prognosegenauigkeit auf echten Werksdaten wurden getestet."
                    ),
                    "evidence": [
                        {"doc_id": hit["doc_id"], "quote": hit["quote"], "section_hint": hit["filename"]}
                        for hit in emc_hits[:2]
                    ],
                    "recommended_question": (
                        "Wie kann ein zeitlich begrenzter Feldtest mit echten Lastgangdaten und "
                        "EMV-Pruefung vor Produktentwicklung aufgesetzt werden?"
                    ),
                }
            )
            c_idx += 1

        # Check 6: Unvalidated maintenance / OPEX costs or IT/OT constraints
        opex_hits = search_documents_tool(context, ["wartungs", "nicht durch piloterfahrung belegt"], max_matches=2)
        if opex_hits:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H3",
                    "finding_type": "untested_assumption",
                    "severity": "medium",
                    "description": (
                        "Die Wirtschaftlichkeit basiert auf ungeprueften Annahmen zu laufenden "
                        "Support-, Wartungs- und Vor-Ort-Kalibrierungskosten."
                    ),
                    "evidence": [
                        {"doc_id": opex_hits[0]["doc_id"], "quote": opex_hits[0]["quote"], "section_hint": opex_hits[0]["filename"]}
                    ],
                    "recommended_question": (
                        "Wie hoch sind realistische Service- und Wartungsaufwaende pro Werk im "
                        "On-Premise-Betrieb?"
                    ),
                }
            )
            c_idx += 1

        # Check 7: Single-customer sample size warning if only 1 interview
        interview_hits = search_documents_tool(context, ["werksleiter", "pilotprojekt"], max_matches=2)
        if interview_hits and len(context.documents) <= 3:
            findings.append(
                {
                    "id": f"C{c_idx}",
                    "target_hypothesis_id": "H1",
                    "finding_type": "untested_assumption",
                    "severity": "medium",
                    "description": (
                        "Kundenbedarf und Zahlungsbereitschaft stuetzen sich bislang auf ein einzelnes "
                        "Kundeninterview (N=1); Generalisierbarkeit ist nicht belegt."
                    ),
                    "evidence": [
                        {"doc_id": interview_hits[0]["doc_id"], "quote": interview_hits[0]["quote"], "section_hint": interview_hits[0]["filename"]}
                    ],
                    "recommended_question": (
                        "Bestaetigen weitere 5 bis 10 Betriebe dieselbe Schmerzhoehe und das "
                        "Pilotbudget bis 25.000 EUR/Jahr?"
                    ),
                }
            )

        return {"findings": findings}

    def _mock_synthesis(self, context: SharedContext) -> dict[str, Any]:
        hd = context.human_decision
        action = hd.action if hd else "gather_more_evidence"
        rationale = hd.rationale if hd else "Keine menschliche Entscheidung hinterlegt."
        focus_areas = hd.focus_areas if hd else []

        action_recommendations = {
            "proceed_with_pilot": (
                "Fokussierten, zeitlich begrenzten Pilot vorbereiten, der gezielt die offenen "
                "technischen und wirtschaftlichen Risiken prueft."
            ),
            "pivot_scope": (
                "Aktuelle Positionierung und Preis-/Architekturannahmen stoppen, Scope neu "
                "zuschneiden und erst nach Aufklaerung der Widersprueche neu testen."
            ),
            "gather_more_evidence": (
                "Noch keine Pilot- oder Bauentscheidung treffen; zuerst gezielte Primaerbelege "
                "zu Kundenbedarf, Technik und Wirtschaftlichkeit erheben."
            ),
            "stop_venture": (
                "Exploration in der aktuellen Form beenden und Erkenntnisse fuer spaetere "
                "Ideen dokumentieren."
            ),
        }

        open_questions = [
            f.recommended_question
            for f in context.critique_findings
            if f.recommended_question
        ]
        if not open_questions:
            open_questions.append("Welche Primaerbelege fehlen noch fuer eine belastbare Gate-Entscheidung?")

        unresolved_risks = [
            f"[{f.id}/{f.severity}] {f.description}"
            for f in context.critique_findings
            if not (hd and f.id in hd.rejected_finding_ids)
        ]

        next_experiments = list(focus_areas) if focus_areas else [
            "Strukturierte Evidenz-Checkliste fuer das naechste Venture-Gate abarbeiten."
        ]

        # Collect unique grounded citations from hypotheses & critique
        seen: set[tuple[str, str]] = set()
        citations: list[dict[str, Any]] = []
        for ref in context.all_evidence_refs():
            key = (ref.doc_id, ref.quote)
            if key not in seen:
                seen.add(key)
                citations.append(
                    {
                        "doc_id": ref.doc_id,
                        "quote": ref.quote,
                        "section_hint": ref.section_hint,
                    }
                )
            if len(citations) >= 6:
                break

        return {
            "decision_summary": (
                f"Menschliche Entscheidung: '{action}'. Begruendung: {rationale} "
                f"(Basis: {len(context.hypotheses)} Hypothesen, "
                f"{len(context.critique_findings)} Kritiker-Befunde)."
            ),
            "recommendation": action_recommendations.get(action, action_recommendations["gather_more_evidence"]),
            "unresolved_risks": unresolved_risks,
            "open_questions": open_questions,
            "next_experiments": next_experiments,
            "citations": citations,
        }

    def _mock_single_agent_baseline(self, context: SharedContext) -> dict[str, Any]:
        """Simulates a single-pass generalist agent without a dedicated Critic role."""
        analyst_out = self._mock_analyst(context)
        hypotheses = analyst_out["hypotheses"]
        citations: list[dict[str, Any]] = []
        for h in hypotheses:
            for ev in h.get("evidence", [])[:1]:
                citations.append(ev)

        return {
            "hypotheses": hypotheses,
            "decision_summary": (
                f"Ein-Agenten-Baseline (ohne separaten Kritiker und ohne HITL-Gate): "
                f"{len(hypotheses)} Hypothesen aus {len(context.documents)} Dokument(en) zusammengefasst."
            ),
            "recommendation": (
                "Erste Exploration fortsetzen und offene Punkte im Team weiter pruefen."
            ),
            "unresolved_risks": [
                "Kein systematischer Widerspruchs- oder Evidenzluecken-Check durch separaten Kritiker."
            ],
            "open_questions": [
                "Sind die bisherigen Annahmen im Kundenkontakt und technisch belastbar?"
            ],
            "next_experiments": [
                "Weitere Gespraeche und technische Klaerung planen."
            ],
            "citations": citations,
        }


def build_llm_client(
    mode: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> LLMClient:
    if mode == "mock":
        return MockLLMClient()
    if mode == "live":
        return OpenAICompatibleClient(api_key=api_key, base_url=base_url, model=model)
    raise ValueError(f"Unsupported mode '{mode}'. Use 'mock' or 'live'.")
