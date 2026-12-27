"""O3: surface rules that run after the checker has rendered the text.

Every change here is proven safe at run time: the text with case and whitespace removed must
equal the checked text with case and whitespace removed. Anything else raises SurfaceError,
so a rule that touches a word or a digit cannot ship silently.

Allowed:
- capitalize the first letter of the text;
- capitalize the words of a value whose slot is typed "name" or "place", only when that
  exact value occurs once in the text (two occurrences would be a guess);
- collapse runs of spaces and remove a space before . , : ; ! ?

Not here, on purpose:
- units: segments._format already joins a value and its unit;
- dates, tables: these need a segment type (see the report). The stubs below say so.
- list joining is done with the Connective("comma") segment, so every word stays checked.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

from organ.graph.errors import GraphError
from organ.graph.segments import Connective

TYPED_KINDS = ("name", "place")


class SurfaceError(GraphError):
    """A surface rule would change the checked text in a way that is not proven safe."""


def _key(text: str) -> str:
    """Text with whitespace removed and case folded: what a casing or spacing change keeps."""
    return re.sub(r"\s+", "", text).casefold()


def _cap_words(raw: str) -> str:
    return re.sub(r"(^|[\s\-'])([a-z])", lambda m: m.group(1) + m.group(2).upper(), raw)


def _typed_casing(text: str, typed_values: Sequence[tuple[str, str]]) -> str:
    for raw, kind in typed_values:
        if kind not in TYPED_KINDS:
            raise SurfaceError("untyped_casing", kind)
        if not raw:
            continue
        hits = list(re.finditer(r"(?<!\w)" + re.escape(raw) + r"(?!\w)", text))
        if not hits:
            raise SurfaceError("casing_slot_missing", raw)
        if len(hits) > 1:
            raise SurfaceError("ambiguous_casing_slot", raw)
        hit = hits[0]
        text = text[:hit.start()] + _cap_words(raw) + text[hit.end():]
    return text


def finish(text: str, typed_values: Sequence[tuple[str, str]] = ()) -> str:
    """Apply surface rules to checked text. `typed_values` is (raw value, "name"|"place")."""
    before = text
    text = _typed_casing(text, typed_values)
    text = re.sub(r"^(\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" ([.,:;!?])", r"\1", text)
    if _key(text) != _key(before):
        raise SurfaceError("surface_changed_claim", "a rule changed more than case or spacing")
    return text


def list_segments(items: Sequence[Any]) -> list[Any]:
    """Join checked segments with commas. The joiner is a Connective, so it is checked too."""
    if not items:
        raise SurfaceError("empty_list", "a list needs at least one item")
    out: list[Any] = [items[0]]
    for item in items[1:]:
        out.extend([Connective("comma"), item])
    return out


def table_segments(*_: Any) -> list[Any]:
    """Tables need a row and cell segment type, which segments.py does not have."""
    raise SurfaceError("table_needs_segment_type", "segments.py has no table segment")


def date_segments(*_: Any) -> list[Any]:
    """Dates need a typed date segment so their rendering can be checked."""
    raise SurfaceError("date_needs_segment_type", "segments.py has no date segment")
