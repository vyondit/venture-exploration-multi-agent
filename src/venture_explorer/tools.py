"""Inspectable Python tools invoked by agents during Venture Exploration.

Every tool call is deterministic, side-effect free on source files, and can be
logged in the workflow trace.
"""

from __future__ import annotations

import re
from typing import Any

from .context import EvidenceRef, SharedContext


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def list_documents_tool(context: SharedContext) -> list[dict[str, Any]]:
    """Return metadata for all source documents in the SharedContext."""
    return [
        {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "title": doc.title,
            "doc_type": doc.doc_type,
            "char_count": len(doc.content),
        }
        for doc in context.documents
    ]


def search_documents_tool(
    context: SharedContext,
    keywords: list[str],
    max_matches: int = 10,
) -> list[dict[str, str]]:
    """Search bullet/sentence lines across documents for any of the given keywords."""
    lowered = [kw.lower().strip() for kw in keywords if kw.strip()]
    if not lowered:
        return []

    matches: list[dict[str, str]] = []
    for doc in context.documents:
        for line in doc.content.splitlines():
            cleaned = line.strip().lstrip("-* ").strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            line_lower = cleaned.lower()
            if any(kw in line_lower for kw in lowered):
                matches.append(
                    {
                        "doc_id": doc.doc_id,
                        "filename": doc.filename,
                        "quote": cleaned,
                    }
                )
                if len(matches) >= max_matches:
                    return matches
    return matches


def verify_citations_tool(
    context: SharedContext,
    evidence_refs: list[EvidenceRef],
) -> dict[str, Any]:
    """Verify that each EvidenceRef points to an existing doc_id and a verbatim substring.

    Mutates each EvidenceRef.verified flag in place and returns a summary dictionary.
    """
    total = len(evidence_refs)
    verified_count = 0
    failures: list[dict[str, str]] = []

    for ref in evidence_refs:
        doc = context.get_document(ref.doc_id)
        if not ref.doc_id or doc is None:
            ref.verified = False
            failures.append(
                {
                    "doc_id": ref.doc_id,
                    "reason": "unknown_doc_id",
                    "quote": ref.quote,
                }
            )
            continue

        norm_quote = _normalize_text(ref.quote)
        norm_content = _normalize_text(doc.content)
        if norm_quote and norm_quote in norm_content:
            ref.verified = True
            verified_count += 1
        else:
            ref.verified = False
            failures.append(
                {
                    "doc_id": ref.doc_id,
                    "reason": "quote_not_found_in_document",
                    "quote": ref.quote,
                }
            )

    rate = (verified_count / total) if total > 0 else 1.0
    return {
        "total": total,
        "verified": verified_count,
        "failed": len(failures),
        "grounding_rate": round(rate, 4),
        "failures": failures,
    }


def detect_document_coverage_tool(context: SharedContext) -> dict[str, Any]:
    """Inspect which typical venture-exploration evidence categories are present."""
    combined_meta = " ".join(
        f"{d.doc_type} {d.title} {d.filename} {d.content[:300]}".lower()
        for d in context.documents
    )
    categories = {
        "customer_evidence": any(
            k in combined_meta
            for k in ("interview", "kunden", "werksleiter", "customer", "sales", "vertrieb")
        ),
        "technical_evidence": any(
            k in combined_meta
            for k in ("techn", "sensor", "edge", "security", "ot", "architektur", "audit")
        ),
        "commercial_economics": any(
            k in combined_meta
            for k in ("unit economics", "kalkulation", "arr", "kosten", "preis", "stromrechnung")
        ),
    }
    missing = [name for name, present in categories.items() if not present]
    return {
        "document_count": len(context.documents),
        "categories": categories,
        "missing_categories": missing,
    }
