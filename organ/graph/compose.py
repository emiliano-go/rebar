"""The composer: plan -> segments -> checked render -> surface.

Every visible claim is a segment that segments.render has checked against the evidence store.
The only free words are the reviewed frames in phrases.py and the connectives in
segments.CONNECTIVES. Surface rules run after the check and are proven to change only case
and spacing (surface.py). If anything is rejected, the result is the fixed refusal text
for the language, with the reason in `reason`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from organ.graph import surface
from organ.graph.errors import GraphError
from organ.graph.phrases import FRAMES, LANGUAGES, REFUSAL, LABEL, Rotation, STYLES, LENGTHS
from organ.graph.response_plan import (Arranger, Goal, Shape, arrange, legal_shapes)
from organ.graph.segments import Aggregate, Connective, Field, Frame, Span, render
from organ.graph.store import EvidenceStore
from organ.graph.trace import NULL_TURN, TurnTrace

LAYOUTS = ("prose", "list", "table")
WRITE_PREFIX = "write:"
ANSWER_KINDS = ("direct", "comparison", "derivation", "missing")


class ComposeError(GraphError):
    """A composer request that is refused before any text is built."""


@dataclass(frozen=True)
class Answer:
    text: str
    shape_ids: tuple[str, ...]
    segments: tuple[Any, ...]


@dataclass(frozen=True)
class Refusal:
    text: str
    reason: str


Result = Answer | Refusal


def _check_language(language: str) -> None:
    if language not in LANGUAGES:
        raise ComposeError("unsupported_language", language)


def _segments_for(shapes: Sequence[Shape], rotation: Rotation, language: str, style: str,
                  length: str) -> list[Any]:
    out: list[Any] = []
    for shape in shapes:
        if shape.kind == "direct":
            p = rotation.pick("answer", language, style, length)
            slots = (("a", Field(shape.evidence_ids[0], ())),)
        elif shape.kind == "comparison":
            p = rotation.pick("comparison", language, style, length, relation=shape.relation or "")
            slots = (("a", Field(shape.evidence_ids[0], ())),
                     ("b", Field(shape.evidence_ids[1], ())))
        elif shape.kind == "derivation":
            p = rotation.pick("derivation", language, style, length)
            value = (Aggregate(shape.aggregate or "", shape.evidence_ids)
                     if shape.aggregate else Field(shape.evidence_ids[0], ()))
            slots = (("a", value),)
        elif shape.kind == "support":
            p = rotation.pick("support", language, style, length)
            slots = (("a", Field(shape.evidence_ids[0], ())),)
            if out:
                out.append(Connective("also"))
        elif shape.kind == "caveats":
            p = rotation.pick("caveat", language, style, length)
            slots = (("a", Field(shape.evidence_ids[0], ())),)
        elif shape.kind == "missing":
            p = rotation.pick("missing", language, style, length)
            slots = (("a", Field(shape.evidence_ids[0], ())),)
        else:
            raise ComposeError("unknown_shape", shape.kind)
        out.append(Frame(p.phrase_id, slots))
    return out


def _typed_values(segments: Sequence[Any], store: EvidenceStore,
                  typed: Mapping[str, str]) -> list[tuple[str, str]]:
    """(raw text, kind) for each field whose evidence is typed as a name or place."""
    found: list[tuple[str, str]] = []

    def walk(seg: Any) -> None:
        if isinstance(seg, Frame):
            for _, sub in seg.slots:
                walk(sub)
        elif isinstance(seg, (Field, Span)) and seg.evidence_id in typed:
            found.append((render([seg], store), typed[seg.evidence_id]))

    for seg in segments:
        walk(seg)
    return found


def compose(store: EvidenceStore, *, goals: Sequence[Goal] = (), language: str = "en",
            style: str = "plain", length: str = "short", layout: str = "prose",
            typed: Mapping[str, str] | None = None, arranger: Arranger | None = None,
            rotation: Rotation | None = None, trace: TurnTrace | None = None) -> Result:
    """Compose an answer from the store, or refuse with the reason."""
    t = trace or NULL_TURN
    _check_language(language)
    if style not in STYLES or length not in LENGTHS:
        raise ComposeError("bad_style", f"{style}/{length}")
    if layout not in LAYOUTS:
        raise ComposeError("bad_layout", layout)
    rotation = Rotation() if rotation is None else rotation
    typed = dict(typed or {})
    try:
        offered = legal_shapes(store, goals)
        shapes = arrange(offered, arranger)
        t.decision("composer", "arrange", [s.shape_id for s in shapes],
                   candidates=[s.shape_id for s in offered],
                   reason="arranger" if arranger is not None else "default order")
        if not any(s.kind in ANSWER_KINDS for s in shapes):
            raise ComposeError("no_answer_shape", "no direct, comparison, derivation, missing")
        segments: list[Any] = []
        if layout == "table":
            surface.table_segments()
        if layout == "list":
            directs = [s for s in shapes if s.kind == "direct"]
            if directs:
                segments.extend(surface.list_segments(
                    [Field(s.evidence_ids[0], ()) for s in directs]))
                segments.append(Connective("period"))
                shapes = tuple(s for s in shapes if s.kind != "direct")
        segments.extend(_segments_for(shapes, rotation, language, style, length))
        t.event("composer", "segments", count=len(segments), layout=layout, language=language)
        text = render(segments, store, FRAMES)
        text = surface.finish(text, _typed_values(segments, store, typed))
    except GraphError as exc:
        t.decision("composer", "compose", "refusal", candidates=["answer", "refusal"],
                   reason=exc.reason)
        return Refusal(REFUSAL[language], exc.reason)
    t.decision("composer", "compose", "answer", candidates=["answer", "refusal"],
               reason=f"{len(shapes)} shapes")
    return Answer(text, tuple(s.shape_id for s in shapes), tuple(segments))


def confirm(store: EvidenceStore, *, label_id: str, value_id: str, receipt_id: str,
            language: str = "en", style: str = "plain",
            typed: Mapping[str, str] | None = None, rotation: Rotation | None = None) -> Result:
    """Formal confirmation of a write, e.g. "Saved. Favorite color: Green.".

    The receipt must be a verified item produced by a write. The checker cannot prove the word
    "Saved" (no relation for it in segments.py), so this precondition stands in for it.
    """
    _check_language(language)
    if style not in STYLES:
        raise ComposeError("bad_style", style)
    rotation = Rotation() if rotation is None else rotation
    typed = dict(typed or {})
    try:
        receipt = store.get(receipt_id)
        produced = str(receipt["produced_by"])
        if receipt["status"] != "verified" or not produced.startswith(WRITE_PREFIX):
            raise ComposeError("no_write_receipt", receipt_id)
        p = rotation.pick("confirm", language, style, "short", relation=LABEL)
        slots = (("label", Field(label_id, ())), ("value", Field(value_id, ())))
        segments = [Frame(p.phrase_id, slots)]
        text = render(segments, store, FRAMES)
        text = surface.finish(text, _typed_values(segments, store, typed))
    except GraphError as exc:
        return Refusal(REFUSAL[language], exc.reason)
    return Answer(text, (f"confirm:{receipt_id}",), tuple(segments))
