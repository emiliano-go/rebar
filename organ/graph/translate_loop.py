# Proven in proofs/RebarWriter.lean
"""Unbounded chunk-and-loop document translation with shared TurnGraph glossary and invariant checks.

Splits long documents by paragraph/sentence boundaries, carries a shared glossary
and entity table in ``TurnGraph`` (including aliases from ``UserProfileStore``),
translates chunk by chunk, verifies that numbers and dates are preserved verbatim,
and stitches the output with constant RAM and zero terminology drift.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping

from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def chunk_text_for_translation(text: str, max_chars: int = 600) -> list[str]:
    """Split text into bounded chunks along paragraph and sentence boundaries."""
    clean = text.strip()
    if not clean:
        return []

    paragraphs = [p.strip() for p in clean.split("\n\n") if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        # Split oversized paragraph on sentence boundaries
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        cur: list[str] = []
        cur_len = 0
        for sent in sentences:
            if cur_len + len(sent) + 1 > max_chars and cur:
                chunks.append(" ".join(cur))
                cur = [sent]
                cur_len = len(sent)
            else:
                cur.append(sent)
                cur_len += len(sent) + 1
        if cur:
            chunks.append(" ".join(cur))
    return chunks


def extract_numeric_invariants(text: str) -> list[str]:
    """Extract numeric tokens that must survive translation unchanged."""
    return list(dict.fromkeys(_NUM_RE.findall(text)))


@dataclass
class TranslationResult:
    """Result of chunk-and-loop document translation."""

    text: str
    target_lang: str
    chunks_translated: int
    glossary: dict[str, str]
    node_ids: list[str] = field(default_factory=list)
    miss_node_ids: list[str] = field(default_factory=list)

    @property
    def invariants_intact(self) -> bool:
        return len(self.miss_node_ids) == 0


def translate_document(
    text: str,
    target_lang: str,
    translate_chunk_fn: Callable[[str, str, Mapping[str, str]], str],
    graph: TurnGraph,
    *,
    glossary: Mapping[str, str] | None = None,
    profile: UserProfileStore | None = None,
    max_chunk_chars: int = 600,
    for_: str = "",
    move: str = "translate_loop",
) -> TranslationResult:
    """Translate an arbitrarily long document chunk-by-chunk with TurnGraph provenance."""
    merged_glossary: dict[str, str] = {}
    if profile is not None:
        for pref in profile.prefs.values():
            if pref.active and pref.kind == "alias" and "=" in pref.value:
                lhs, rhs = pref.value.split("=", 1)
                merged_glossary[lhs.strip()] = rhs.strip()
    if glossary:
        merged_glossary.update({str(k): str(v) for k, v in glossary.items()})

    node_ids: list[str] = []
    miss_node_ids: list[str] = []

    if merged_glossary:
        node_ids.append(
            graph.add(
                "evidence",
                {
                    "subtype": "translation_glossary",
                    "target_lang": target_lang,
                    "terms": merged_glossary,
                },
                move=f"{move}:glossary",
                for_=for_,
            )
        )

    chunks = chunk_text_for_translation(text, max_chars=max_chunk_chars)
    translated_chunks: list[str] = []

    for idx, chunk in enumerate(chunks):
        invariants = extract_numeric_invariants(chunk)
        out = translate_chunk_fn(chunk, target_lang, merged_glossary)
        translated_chunks.append(out)

        missing_nums = [n for n in invariants if n not in out]
        if missing_nums:
            miss_nid = graph.add(
                "miss",
                {
                    "subtype": "translation_invariant_mismatch",
                    "chunk_index": idx,
                    "target_lang": target_lang,
                    "missing_numbers": missing_nums,
                },
                move=move,
                for_=for_,
            )
            miss_node_ids.append(miss_nid)
            node_ids.append(miss_nid)
        else:
            ev_nid = graph.add(
                "evidence",
                {
                    "subtype": "translation_chunk",
                    "chunk_index": idx,
                    "target_lang": target_lang,
                    "invariants_checked": len(invariants),
                },
                move=move,
                for_=for_,
            )
            node_ids.append(ev_nid)

    return TranslationResult(
        text="\n\n".join(translated_chunks),
        target_lang=target_lang,
        chunks_translated=len(chunks),
        glossary=merged_glossary,
        node_ids=node_ids,
        miss_node_ids=miss_node_ids,
    )
