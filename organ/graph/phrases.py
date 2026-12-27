"""O2: the phrase table. Sentence frames with typed holes, keyed by intent, language, style, length.

Each row is a claim-free frame or a relation-declaring frame. A relation-declaring row
carries its relation, and segments.py checks it against evidence before the text is
accepted. Holes take checked segments only; the words here are the only free text.

DRAFT: these rows were written by an agent and have not been reviewed. Review is the gate
(design: unreviewed frames never ship). Edit this table only through review.

Row fields: (intent, language, style, length, relation, text). Style and length may be
"any". An exact match on style or length beats an "any" match. Within the best matches,
Rotation cycles, so no frame repeats until all of them have been used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from organ.graph.errors import GraphError
from organ.graph.segments import RELATIONS, FrameSpec

INTENTS = ("answer", "support", "caveat", "missing", "derivation", "confirm", "comparison")
LANGUAGES = ("en", "es")
STYLES = ("plain", "formal")
LENGTHS = ("short", "long")
ANY = "any"
LABEL = "label"

#: Fixed refusal text. The reason is returned beside it, never inside it.
REFUSAL = {"en": "I can't support an answer.", "es": "No puedo respaldar una respuesta."}


class PhraseError(GraphError):
    """A phrase lookup or table row is not allowed."""


ROWS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("answer", "en", ANY, ANY, LABEL, "{a}."),
    ("answer", "en", ANY, ANY, LABEL, "Answer: {a}."),
    ("answer", "en", "plain", "long", LABEL, "Based on the evidence, {a}."),
    ("answer", "en", "plain", "long", LABEL, "From the evidence: {a}."),
    ("answer", "en", "formal", ANY, LABEL, "According to the evidence, {a}."),
    ("answer", "en", "formal", ANY, LABEL, "The evidence gives {a}."),
    ("answer", "es", ANY, ANY, LABEL, "{a}."),
    ("answer", "es", ANY, ANY, LABEL, "Respuesta: {a}."),
    ("answer", "es", "plain", "long", LABEL, "Según la evidencia, {a}."),
    ("answer", "es", "plain", "long", LABEL, "Con base en la evidencia: {a}."),
    ("answer", "es", "formal", ANY, LABEL, "De acuerdo con la evidencia, {a}."),
    ("answer", "es", "formal", ANY, LABEL, "La evidencia indica: {a}."),
    ("support", "en", ANY, ANY, LABEL, "Supporting evidence: {a}."),
    ("support", "en", ANY, ANY, LABEL, "Source: {a}."),
    ("support", "es", ANY, ANY, LABEL, "Evidencia de apoyo: {a}."),
    ("support", "es", ANY, ANY, LABEL, "Fuente: {a}."),
    ("caveat", "en", ANY, ANY, LABEL, "Caveat: {a}."),
    ("caveat", "en", ANY, ANY, LABEL, "Note: {a}."),
    ("caveat", "es", ANY, ANY, LABEL, "Advertencia: {a}."),
    ("caveat", "es", ANY, ANY, LABEL, "Nota: {a}."),
    ("missing", "en", ANY, ANY, LABEL, "Not found: {a}."),
    ("missing", "en", ANY, ANY, LABEL, "No evidence for: {a}."),
    ("missing", "es", ANY, ANY, LABEL, "No encontrado: {a}."),
    ("missing", "es", ANY, ANY, LABEL, "Sin evidencia para: {a}."),
    ("derivation", "en", ANY, ANY, LABEL, "Result: {a}."),
    ("derivation", "en", ANY, ANY, LABEL, "Value: {a}."),
    ("derivation", "es", ANY, ANY, LABEL, "Resultado: {a}."),
    ("derivation", "es", ANY, ANY, LABEL, "Valor: {a}."),
    ("confirm", "en", ANY, ANY, LABEL, "Saved. {label}: {value}."),
    ("confirm", "en", "formal", ANY, LABEL, "Confirmed as saved. {label}: {value}."),
    ("confirm", "es", ANY, ANY, LABEL, "Guardado. {label}: {value}."),
    ("confirm", "es", "formal", ANY, LABEL, "Confirmado como guardado. {label}: {value}."),
    ("comparison", "en", ANY, ANY, "gt", "{a} is greater than {b}."),
    ("comparison", "en", ANY, ANY, "gt", "{a} is larger than {b}."),
    ("comparison", "en", ANY, ANY, "lt", "{a} is less than {b}."),
    ("comparison", "en", ANY, ANY, "lt", "{a} is smaller than {b}."),
    ("comparison", "en", ANY, ANY, "eq", "{a} equals {b}."),
    ("comparison", "en", ANY, ANY, "eq", "{a} is equal to {b}."),
    ("comparison", "en", ANY, ANY, "left_of", "{a} is left of {b}."),
    ("comparison", "en", ANY, ANY, "right_of", "{a} is right of {b}."),
    ("comparison", "en", ANY, ANY, "above", "{a} is above {b}."),
    ("comparison", "en", ANY, ANY, "below", "{a} is below {b}."),
    ("comparison", "en", ANY, ANY, "inside", "{a} is inside {b}."),
    ("comparison", "en", ANY, ANY, "overlaps", "{a} overlaps {b}."),
    ("comparison", "es", ANY, ANY, "gt", "{a} es mayor que {b}."),
    ("comparison", "es", ANY, ANY, "gt", "{a} supera a {b}."),
    ("comparison", "es", ANY, ANY, "lt", "{a} es menor que {b}."),
    ("comparison", "es", ANY, ANY, "lt", "{a} es inferior a {b}."),
    ("comparison", "es", ANY, ANY, "eq", "{a} es igual a {b}."),
    ("comparison", "es", ANY, ANY, "left_of", "{a} está a la izquierda de {b}."),
    ("comparison", "es", ANY, ANY, "right_of", "{a} está a la derecha de {b}."),
    ("comparison", "es", ANY, ANY, "above", "{a} está encima de {b}."),
    ("comparison", "es", ANY, ANY, "below", "{a} está debajo de {b}."),
    ("comparison", "es", ANY, ANY, "inside", "{a} está dentro de {b}."),
    ("comparison", "es", ANY, ANY, "overlaps", "{a} se superpone con {b}."),
)


@dataclass(frozen=True)
class Phrase:
    phrase_id: str
    intent: str
    language: str
    style: str
    length: str
    relation: str
    text: str

    def spec(self) -> FrameSpec:
        return FrameSpec(self.text, self.relation)


def _build() -> tuple[Phrase, ...]:
    out: list[Phrase] = []
    for intent, language, style, length, relation, text in ROWS:
        if intent not in INTENTS or language not in LANGUAGES:
            raise PhraseError("bad_row", f"{intent}/{language}")
        if style not in (*STYLES, ANY) or length not in (*LENGTHS, ANY):
            raise PhraseError("bad_row", f"{intent}/{style}/{length}")
        if relation != LABEL and relation not in RELATIONS:
            raise PhraseError("bad_row", relation)
        if (intent == "comparison") != (relation != LABEL):
            raise PhraseError("bad_row", "comparison rows declare a relation, others are labels")
        key = (intent, language, style, length, relation)
        n = sum(1 for p in out if (p.intent, p.language, p.style, p.length, p.relation) == key)
        phrase_id = f"{intent}.{language}.{style}.{length}.{relation}.{n + 1}"
        out.append(Phrase(phrase_id, intent, language, style, length, relation, text))
        out[-1].spec()  # validates slots against the relation, loudly, at import
    return tuple(out)


TABLE: tuple[Phrase, ...] = _build()
#: The map segments.render takes. Keys are phrase ids.
FRAMES: dict[str, FrameSpec] = {p.phrase_id: p.spec() for p in TABLE}


class Rotation:
    """Per-key cursor over the best-matching frames.

    Create one per conversation and pass it in; a fresh one starts again at the first frame.
    """

    def __init__(self) -> None:
        self._cursor: dict[tuple[Any, ...], int] = {}

    def pick(self, intent: str, language: str, style: str, length: str,
             relation: str = LABEL) -> Phrase:
        if style not in STYLES or length not in LENGTHS:
            raise PhraseError("bad_key", f"style {style!r}, length {length!r}")
        candidates = _candidates(intent, language, style, length, relation)
        key = (intent, language, style, length, relation)
        i = self._cursor.get(key, 0)
        self._cursor[key] = i + 1
        return candidates[i % len(candidates)]


def _candidates(intent: str, language: str, style: str, length: str,
                relation: str) -> tuple[Phrase, ...]:
    if intent not in INTENTS or language not in LANGUAGES:
        raise PhraseError("unknown_key", f"{intent}/{language}")

    def exact(p: Phrase) -> int:
        return (p.style == style) + (p.length == length)

    matches = [p for p in TABLE
               if p.intent == intent and p.language == language and p.relation == relation
               and p.style in (style, ANY) and p.length in (length, ANY)]
    if not matches:
        raise PhraseError("no_frame", f"{intent}/{language}/{style}/{length}/{relation}")
    best = max(exact(p) for p in matches)
    return tuple(p for p in matches if exact(p) == best)
