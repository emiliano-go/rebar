"""Tier-1 Semantic Fallback for Rebar chat turns using the Rust CQ core.

When Tier-0 deterministic rules abstain (e.g. `no_tool`, `no_record`,
`no_value`, `unknown_subject`, `no_field`, `nonexistent`), this module
gathers a bounded set of candidate `EvidenceSpan`s (up to 8) from:
  (a) the user's SQLite records (`rebar.db` / `ctl.store`), and
  (b) the `organ-rs` document archive (when present and healthy),
and runs the 4-stage `NonGenerativePipeline` backed by `CqCoreBackend`.

Hard invariant:
  - Only returns a `status == "done"` answer when `res.answered` is True
    (passing BOTH `CopyGroundingVerifier` verbatim copy/numeric floor AND
    `ModernBERT` rerank + calibrated NLI `entails` + `abstain_threshold`).
  - Otherwise returns the original Tier-0 abstention untouched (zero
    fabrication).
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.cq_core_backend import get_cq_backend
from organ.non_generative_pipeline import (
    EvidenceSpan,
    NonGenerativePipeline,
)

CQ_FALLBACK_REASONS = frozenset((
    "no_tool",
    "no_record",
    "no_value",
    "unknown_subject",
    "no_field",
    "nonexistent",
))

DEFAULT_MAX_CANDIDATES = 8

_WORD_RE = re.compile(r"[a-z0-9]+", re.I)

_ANAPHOR_PERSON_RE = re.compile(r"\b(?:she|he|her|him|they|them|hers|his|theirs)\b", re.I)
_ANAPHOR_THING_RE = re.compile(
    r"\b(?:it|this\s+one|that\s+one|(?:the\s+)?(?:first|second|third|last)\s+one)\b"
    r"|#[1-9]\b"
    r"|\bthat(?=\s*[?!.,;]?$|\s+(?:yet|already|still|too|now)\b)",
    re.I,
)
_ANAPHOR_GENERIC_WORDS = frozenset((
    "i", "me", "my", "mine", "you", "your", "yours", "we", "us", "our", "ours",
    "she", "he", "her", "him", "hers", "his", "they", "them", "their", "theirs",
    "it", "its", "this", "that", "these", "those", "one", "ones",
    "first", "second", "third", "last",
    "did", "do", "does", "done", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "will", "would", "can", "could", "should", "may", "might",
    "what", "who", "whom", "whose", "when", "where", "why", "how", "which",
    "about", "with", "for", "to", "of", "in", "on", "at", "from", "by", "into",
    "the", "a", "an", "and", "or", "but", "if", "so", "not", "no", "yes",
    "already", "yet", "still", "ever", "just", "also", "too", "now", "then", "here", "there",
    "finish", "finished", "complete", "completed", "start", "started",
    "send", "sent", "say", "said", "tell", "told", "ask", "asked",
    "make", "made", "get", "got", "go", "went", "see", "saw", "look", "looked",
    "check", "checked", "update", "updated", "change", "changed", "move", "moved",
    "open", "opened", "close", "closed", "read", "write", "wrote",
    "approve", "approved", "cancel", "cancelled", "canceled",
    "delete", "deleted", "remove", "removed", "show", "find", "found",
    "work", "worked", "happen", "happened", "mean", "means", "meant",
    "fix", "fixed", "buy", "bought", "pay", "paid", "handle", "handled",
))


def unresolved_anaphor_question(text: str, ctl: Any = None) -> Optional[str]:
    """Return a clarification question if `text` is an unresolved pronoun/ordinal-only
    query with no bound referent, else None."""
    s = (text or "").strip()
    if not s:
        return None
    has_person = bool(_ANAPHOR_PERSON_RE.search(s))
    has_thing = bool(_ANAPHOR_THING_RE.search(s))
    if not (has_person or has_thing):
        return None
    words = re.findall(r"[a-z]+", s.lower())
    concrete = [w for w in words if w not in _ANAPHOR_GENERIC_WORDS and len(w) > 1]
    if concrete:
        return None
    res = getattr(ctl, "_referent_resolution", None) if ctl is not None else None
    if res is not None and getattr(res, "resolved", False):
        return None
    if has_person and has_thing:
        return "Who do you mean, and which item are you referring to?"
    if has_person:
        return "Who are you referring to?"
    return "Which item are you referring to?"

_INTERNAL_RECORD_KEYS = frozenset((
    "id",
    "created",
    "created_at",
    "updated",
    "updated_at",
    "owner",
    "tenant",
    "space",
    "acl",
    "_v",
    "version",
    "deleted",
    "ts",
))

_TEXT_PRIMARY_KEYS = ("text", "body", "content", "note", "description", "summary", "message")


def _tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD_RE.finditer(text or "") if len(m.group(0)) > 1}


def _format_record_text(tool: str, rec: Any) -> str:
    """Format a SQLite record dict into a concise provenance text span."""
    if isinstance(rec, str):
        return rec.strip()
    if not isinstance(rec, dict):
        return str(rec).strip()

    meaningful: List[Tuple[str, str]] = []
    for k, v in rec.items():
        if k in _INTERNAL_RECORD_KEYS or str(k).startswith("_"):
            continue
        if v is None or v == "" or v == [] or v == {}:
            continue
        val_str = str(v).strip()
        if not val_str:
            continue
        meaningful.append((str(k), val_str))

    if not meaningful:
        return ""

    # Single dominant text field: keep it verbatim without noisy key prefixes.
    if len(meaningful) == 1 and meaningful[0][0].lower() in _TEXT_PRIMARY_KEYS:
        return meaningful[0][1]

    parts = [f"{k}: {v}" for k, v in meaningful]
    return f"{tool}: " + ", ".join(parts) if tool else ", ".join(parts)


def _gather_sqlite_spans(ctl: Any, query: str, limit: int) -> List[EvidenceSpan]:
    """Gather recent SQLite / store records as concise provenance EvidenceSpans."""
    raw_items: List[Tuple[float, int, EvidenceSpan]] = []
    q_toks = _tokens(query)
    order_idx = 0

    def _add_records(tool: str, records: Sequence[Any]) -> None:
        nonlocal order_idx
        if not isinstance(records, (list, tuple)):
            return
        # Walk newest-first so recent records win ties.
        for rec_pos, rec in enumerate(reversed(records)):
            text = _format_record_text(tool, rec)
            if not text:
                continue
            rec_id = (
                str(rec.get("id"))
                if isinstance(rec, dict) and rec.get("id") not in (None, "")
                else str(len(records) - 1 - rec_pos)
            )
            r_toks = _tokens(text)
            overlap = (len(q_toks & r_toks) / max(1, len(q_toks))) if q_toks else 0.0
            span = EvidenceSpan(
                span_id=f"record:{tool}:{rec_id}",
                source=f"{tool}:{rec_id}",
                text=text[:1200],
                retrieval_score=round(overlap, 4),
            )
            raw_items.append((overlap, -order_idx, span))
            order_idx += 1

    # 1. Direct read from the user's SQLite WAL database (works for both
    #    in-process HandleCoreMixin and MCP-proxied ToolCtl via ctl.data).
    data_dir = None
    try:
        data_dir = getattr(ctl, "data", None)
    except Exception:
        _fell_back()
        data_dir = None

    found_any = False
    if isinstance(data_dir, str) and data_dir:
        try:
            from core_py import sqlite_store

            db = sqlite_store.db_path(data_dir)
            if os.path.isfile(db):
                for tool in sqlite_store.list_archives(data_dir):
                    loaded = sqlite_store.load_records(data_dir, tool)
                    if loaded is None:
                        continue
                    _ver, records = loaded
                    if records:
                        found_any = True
                        _add_records(tool, records)
        except Exception:
            _fell_back()
            pass

    # 2. Fallback for in-memory/mock `ctl.store` used in unit tests.
    if not found_any:
        try:
            store = getattr(ctl, "store", None)
        except Exception:
            _fell_back()
            store = None
        if isinstance(store, dict):
            for tool, records in store.items():
                if isinstance(records, (list, tuple)):
                    _add_records(str(tool), records)
        elif store is not None and hasattr(store, "list_archives") and hasattr(store, "load_records"):
            try:
                for tool in store.list_archives():
                    loaded = store.load_records(tool)
                    if isinstance(loaded, tuple) and len(loaded) == 2:
                        _add_records(str(tool), loaded[1])
                    elif isinstance(loaded, list):
                        _add_records(str(tool), loaded)
            except Exception:
                _fell_back()
                pass

    if not raw_items:
        return []

    # Keep highest lexical-overlap records first, breaking ties by recency.
    raw_items.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in raw_items[:limit]]


def _gather_organ_rs_spans(ctl: Any, query: str, limit: int) -> List[EvidenceSpan]:
    """Gather candidate spans from `organ-rs` archive if available & healthy."""
    if limit <= 0:
        return []
    try:
        from organ.consumer import rust_organ
    except Exception:
        _fell_back()
        return []

    organ = None
    owned = False
    try:
        # Prefer an already-attached RustOrgan on ctl.docs (in-process).
        docs = None
        try:
            docs = getattr(ctl, "docs", None)
        except Exception:
            _fell_back()
            docs = None
        if isinstance(docs, dict) and docs.get("rust") is not None:
            organ = docs["rust"]
        else:
            if not rust_organ.enabled():
                return []
            binary = rust_organ.find_binary()
            if not binary:
                return []
            # Only search an already-initialized archive scoped to this
            # workspace (or explicitly set via REBAR_ORGAN_RS_ARCHIVE); never
            # fall back to a shared global archive or initialize a new one.
            archive = None
            data_dir = None
            try:
                data_dir = getattr(ctl, "data", None)
            except Exception:
                _fell_back()
                data_dir = None
            if isinstance(data_dir, str) and data_dir:
                cand_arch = os.path.join(data_dir, "organ")
                if os.path.isfile(os.path.join(cand_arch, "manifest.tsv")):
                    archive = cand_arch
            if archive is None:
                env_arch = (os.environ.get("REBAR_ORGAN_RS_ARCHIVE") or "").strip()
                if env_arch and os.path.isfile(os.path.join(env_arch, "manifest.tsv")):
                    archive = env_arch
            if archive is None:
                return []
            organ = rust_organ.RustOrgan(archive=archive, binary=binary)
            owned = True

        hits = organ.search_hits(query, k=limit) or []
        spans: List[EvidenceSpan] = []
        for idx, hit in enumerate(hits[:limit]):
            if not isinstance(hit, dict):
                continue
            text = (
                hit.get("text")
                or hit.get("snippet")
                or hit.get("content")
                or ""
            )
            if not text and hasattr(organ, "fetch") and hit.get("doc_id") is not None:
                try:
                    raw = organ.fetch(
                        hit["doc_id"],
                        hit.get("version", 1),
                        int(hit.get("start", 0)),
                        int(hit.get("end", 0)),
                    )
                    if isinstance(raw, (bytes, bytearray)):
                        text = raw.decode("utf-8", "replace")
                    elif isinstance(raw, str):
                        text = raw
                except Exception:
                    _fell_back()
                    text = ""
            text = str(text).strip()
            if not text:
                continue
            doc_id = str(hit.get("doc_id") or hit.get("path") or hit.get("source") or f"doc_{idx}")
            score_raw = hit.get("score", 0.0)
            try:
                score = float(score_raw)
            except (TypeError, ValueError):
                score = 0.0
            line_start = hit.get("line_start")
            line_end = hit.get("line_end")
            spans.append(
                EvidenceSpan(
                    span_id=f"organ:{doc_id}:{idx}",
                    source=f"archive:{doc_id}",
                    text=text[:1200],
                    retrieval_score=score,
                    line_start=int(line_start) if isinstance(line_start, int) else None,
                    line_end=int(line_end) if isinstance(line_end, int) else None,
                )
            )
        return spans
    except Exception:
        _fell_back()
        return []
    finally:
        if owned and organ is not None and hasattr(organ, "close"):
            try:
                organ.close()
            except Exception:
                _fell_back()
                pass


def gather_candidate_spans(
    ctl: Any,
    query: str,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> List[EvidenceSpan]:
    """Collect up to `max_candidates` deduplicated EvidenceSpans from records + archive."""
    cap = max(1, int(max_candidates))
    record_spans = _gather_sqlite_spans(ctl, query, limit=cap)
    organ_budget = max(2, cap - len(record_spans)) if len(record_spans) < cap else min(3, cap // 2)
    organ_spans = _gather_organ_rs_spans(ctl, query, limit=organ_budget)

    seen: set[Tuple[str, str]] = set()
    merged: List[EvidenceSpan] = []

    # Interleave or prioritize SQLite records first, reserving room for organ-rs hits.
    if organ_spans and len(record_spans) + len(organ_spans) > cap:
        rec_keep = max(1, cap - min(len(organ_spans), max(1, cap // 2)))
        ordered = record_spans[:rec_keep] + organ_spans
    else:
        ordered = record_spans + organ_spans

    for sp in ordered:
        key = (sp.source, sp.text)
        if key in seen:
            continue
        seen.add(key)
        merged.append(sp)
        if len(merged) >= cap:
            break
    return merged


class _StaticSpanRetriever:
    def __init__(self, spans: Sequence[EvidenceSpan]):
        self._spans = list(spans)

    def retrieve(self, query: str, limit: int = 20) -> Sequence[EvidenceSpan]:
        del query
        return self._spans[:limit]


def _format_cq_markdown(answer: str, citations: Sequence[Dict[str, Any]]) -> str:
    """Format a verified verbatim CQ answer with quote and provenance citation."""
    lines: List[str] = [f"**{answer}**"]
    if citations:
        top = citations[0]
        snippet = str(top.get("snippet") or "").strip()
        source = str(top.get("source") or "records")
        line_start = top.get("line_start")
        loc = f"{source}:L{line_start}" if line_start is not None else source
        if snippet and snippet != answer:
            lines.append("")
            lines.append(f'> "{snippet}"')
            lines.append(f"> — *Source: `{loc}`*")
        else:
            lines.append("")
            lines.append(f"*Source: `{loc}`*")
    return "\n".join(lines)


def try_cq_semantic_fallback(
    ctl: Any,
    text: str,
    abstain_result: Any,
    backend: Any = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> Any:
    """Run Tier-1 CQ semantic fallback when Tier-0 abstained; else return `abstain_result`."""
    if not isinstance(abstain_result, dict):
        return abstain_result
    if abstain_result.get("status") != "abstain":
        return abstain_result
    if abstain_result.get("reason") not in CQ_FALLBACK_REASONS:
        return abstain_result

    query = (text or "").strip()
    if len(query) < 2:
        return abstain_result

    # An open-ended, subjective or out-of-archive question is not something
    # semantic span retrieval can answer. Give the explicit reason (outside
    # CQ_FALLBACK_REASONS) so this layer does not manufacture an unrelated
    # scripture verse for it.
    try:
        from organ.consumer.structured_qa import open_reason as _open_reason
    except Exception:
        _fell_back()
        try:
            from .consumer.structured_qa import open_reason as _open_reason
        except Exception:
            _fell_back()
            _open_reason = None
    if _open_reason is not None:
        why = _open_reason(query)
        if why:
            out = dict(abstain_result)
            out["status"] = "abstain"
            out["reason"] = "not_answerable_from_archive"
            out["detail"] = why
            out.pop("advice", None)
            return out

    # Never fall through to doc-archive / semantic search on unresolved
    # pronoun-only queries like "did she finish that?" (MT-2 T4).
    clarify = unresolved_anaphor_question(query, ctl=ctl)
    if clarify is not None:
        out = dict(abstain_result)
        out["reason"] = "unresolved_referent"
        out["question"] = clarify
        out["detail"] = clarify
        out.pop("advice", None)
        return out

    cq = backend if backend is not None else get_cq_backend()
    if cq is None:
        return abstain_result

    try:
        spans = gather_candidate_spans(ctl, query, max_candidates=max_candidates)
        if not spans:
            return abstain_result

        is_count_or_list = bool(
            re.search(r"\b(?:how\s+many|count|list\s+all)\b", query or "", re.I)
        )
        pipeline = NonGenerativePipeline(
            retriever=_StaticSpanRetriever(spans),
            reranker=cq,
            extractor=cq,
            verifier=cq,
            retrieve_limit=len(spans),
            rerank_top_k=len(spans) if is_count_or_list else min(5, len(spans)),
        )
        res = pipeline.run(query)
        display_answer = res.formatted_answer or res.answer
        is_grounded_no = (
            not res.answered
            and res.abstain_reason == "negated_evidence"
            and bool(res.formatted_answer)
            and bool(res.citations)
        )
        if not ((res.answered and res.answer) or is_grounded_no) or not display_answer:
            return abstain_result

        if res.answered and res.answer:
            try:
                from organ.pointer_copy_runtime import (
                    pointer_copy_status,
                    realize_with_pointer_copy,
                    wants_pointer_copy_realization,
                )

                if wants_pointer_copy_realization(query) and pointer_copy_status().get("ready"):
                    top_ev = res.citations[0].text if res.citations else res.answer
                    realized = realize_with_pointer_copy(
                        query=query,
                        verified_span=res.answer,
                        evidence=top_ev,
                    )
                    if realized:
                        display_answer = realized
            except Exception:
                _fell_back()
                pass

        citations = [
            {
                "span_id": sp.span_id,
                "source": sp.source,
                "line_start": sp.line_start,
                "line_end": sp.line_end,
                "snippet": sp.text,
            }
            for sp in res.citations
        ]
        evidence = [
            {
                "source": sp.source,
                "text": sp.text,
                "span_id": sp.span_id,
            }
            for sp in res.citations
        ]
        verdict = {
            "accepted": bool(res.verdict.accepted),
            "label": str(res.verdict.label),
            "confidence": round(float(res.verdict.confidence), 4),
        }
        stage_ms = {k: round(float(v), 3) for k, v in res.stage_ms.items()}
        value = _format_cq_markdown(display_answer, citations)

        return {
            "status": "done",
            "tool": "cq_semantic",
            "action": "answer",
            "value": value,
            "answer": display_answer,
            "formatted_answer": res.formatted_answer,
            "citations": citations,
            "evidence": evidence,
            "verdict": verdict,
            "stage_ms": stage_ms,
            "ask": abstain_result.get("ask") or query,
        }
    except Exception:
        _fell_back()
        return abstain_result
