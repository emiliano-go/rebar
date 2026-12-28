"""Generic string, format and default candidates."""
import re
from typing import Any

from organ.call_binder import month_spans
from organ.value_completion_parts.common import (Candidate, _anchor_positions,
                                                 _anchored_segment, _decl_text,
                                                 _field_words)


# ---------------------------------------------------------------------------
# generic strings, defaults and the candidate set
# ---------------------------------------------------------------------------

def _string_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    out: list[Candidate] = []
    words = _field_words(field)
    anchors = _anchor_positions(text, words)
    anchor_re = r"(?:%s)" % "|".join(re.escape(w) for w in words) if words \
        else None
    segment = _anchored_segment(text, anchors)
    if segment:
        # "name: Ada" / "the name is Ada"
        m = re.search(r"(?:is|:|=|called|named)\s+"
                      r"(['\"]?)([^,;.\n]{1,80})\1", segment, re.I)
        if m:
            value = m.group(2).strip()
            if value and not re.fullmatch(r"(?:the|a|an|and|or)", value,
                                         re.I):
                out.append(Candidate(value=value, mode="copy",
                                     span=(anchors[0] + m.start(2),
                                           anchors[0] + m.end(2)),
                                     surface=value, score=0.8,
                                     meta={"source": "anchored"}))
        for q in re.finditer(r"['\"]([^'\"]{1,80})['\"]", segment):
            out.append(Candidate(value=q.group(1), mode="copy",
                                 span=(anchors[0] + q.start(1),
                                       anchors[0] + q.end(1)),
                                 surface=q.group(1), score=0.85,
                                 meta={"source": "quoted"}))
    if anchor_re:
        # "use X for the field", "X is the field", "field: X"
        patterns = (
            (r"\b(?:use|set)\s+(?P<v>[^,;.\n]{1,60}?)\s+(?:for|as)\s+"
             r"(?:the\s+)?%s\b" % anchor_re, 0.9),
            (r"\b(?P<v>[^,;.\n]{1,60}?)\s+(?:is|for)\s+(?:the\s+)?%s\b"
             % anchor_re, 0.75),
            (r"\b%s\b\s*(?:is|:|=)\s*(?P<v>[^,;.\n]{1,60})" % anchor_re, 0.8),
        )
        for pattern, score in patterns:
            for m in re.finditer(pattern, text, re.I):
                value = m.group("v").strip().strip("'\"")
                value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.I)
                if not value or len(value) > 60:
                    continue
                out.append(Candidate(value=value, mode="copy",
                                     span=(m.start("v"), m.end("v")),
                                     surface=value, score=score,
                                     meta={"source": "label"}))
    for kind, value, start, end, score in month_spans(text):
        if re.search(r"\bmonth\b", _decl_text(field, decl)):
            out.append(Candidate(value=value, mode="month",
                                 span=(start, end), surface=value,
                                 score=score, meta={}))
    return out


def _format_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    """The output shape a request names: "in the form of dictionary"."""
    out: list[Candidate] = []
    for m in re.finditer(
            r"\b(?:in the form of|return(?:ed)? as|output as|format(?:ted)? as"
            r"|as an?)\s+([A-Za-z][\w -]{1,30})", text, re.I):
        value = m.group(1).strip().lower()
        out.append(Candidate(value=value, mode="format",
                             span=(m.start(1), m.end(1)), surface=value,
                             score=0.7, meta={}))
    return out


def _default_candidate(field: str, decl: Any) -> list[Candidate]:
    if not isinstance(decl, dict) or "default" not in decl:
        return []
    value = decl.get("default")
    if value is None:
        return []
    return [Candidate(value=value, mode="default", span=None, surface="",
                      score=0.6, meta={"declared": True})]
