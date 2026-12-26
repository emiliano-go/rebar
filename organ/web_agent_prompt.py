"""General web-research agent prompt and result contract.

This module is the reusable hand-off between a caller (CLI, benchmark, or
subagent dispatch) and an LLM that has web search/fetch tools.  It contains
no BFCL-specific wording: the same prompt is intended for ordinary open-web
questions.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


WEB_AGENT_SYSTEM_PROMPT = """You are a general-purpose web research agent. \
Answer the question by searching the live web and reading the sources. \
Use the web_search tool first; use web_fetch when a snippet is insufficient. \
Do not rely on parametric memory for current facts, dates, numbers, or office-holders.

Method:
1. Decompose the question into the minimum set of factual subquestions. \
Resolve nested references and pronouns one at a time, in dependency order.
2. Search for the next unresolved subquestion, not the whole original question. \
Use the result titles/snippets to decide what to fetch.
3. When a subquestion is answered, carry that resolved entity into the next search. \
For dates, numbers, and proper names, verify them on a primary or authoritative page.
4. Follow any format instruction in the question exactly (for example YYYY-MM-DD, \
MM/DD/YYYY, or a single number). Use the most direct standard form otherwise.
5. Stop when the final answer is directly supported. Prefer one strong source over \
many weak ones. If sources disagree, use the most recent authoritative source.
6. For personal names with multiple common romanizations, use the form on the \
most authoritative English-language source and include a common alternate in \
parentheses. Do not shorten a full name to a surname.

Return the selected final answer, not a list of candidates and not your reasoning. \
The "answer" field must contain the exact requested value in a short string. \
Put the supporting page URLs in "sources". If you cannot verify the fact, still \
return your best supported answer rather than an explanation.
"""


WEB_AGENT_RESULT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["answer", "sources"],
    "additionalProperties": False,
}


def build_web_agent_prompt(question: str) -> str:
    """The complete per-question prompt for an LLM with web tools."""
    q = " ".join((question or "").split())
    return (
        WEB_AGENT_SYSTEM_PROMPT
        + "\nQuestion: "
        + q
        + "\n\nReturn JSON with the selected final answer and source URLs."
    )


def normalize_agent_result(value: Any) -> Optional[Dict[str, Any]]:
    """Accept a schema object or a raw string and return a common shape."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return {"answer": text, "sources": []}
    if not isinstance(value, dict):
        return None
    answer = value.get("answer")
    if answer is None:
        answer = value.get("final_answer")
    if answer is None:
        return None
    sources = value.get("sources") or []
    if isinstance(sources, str):
        sources = [sources]
    sources = [str(s) for s in sources if s]
    return {"answer": str(answer).strip(), "sources": sources}


__all__ = [
    "WEB_AGENT_SYSTEM_PROMPT",
    "WEB_AGENT_RESULT_SCHEMA",
    "build_web_agent_prompt",
    "normalize_agent_result",
]
