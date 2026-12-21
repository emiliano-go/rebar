#!/usr/bin/env python3
"""Contract-carrying argument binding for BFCL-style tool calls.

The measured gap this addresses: a provenance-only FSM admits 69.5% of gold
arguments (they are literal spans) and cannot tell a right argument from a
wrong one, because both are grounded spans; 30.5% of gold arguments are not
spans at all (unit conversions, enum spellings, symbolic expressions, ranges,
booleans).  This module compiles the function schema into a *typed contract*
and binds every field through a derivation that carries a certificate:

  C0  explicit anchor in the text  ("base of 10", "a = 1")
  C1  typed derivation             (unit suffix, enum normal form, default,
                                   boolean polarity, range "between 1 and 3")
  C2  ordered residual             (unconsumed numbers in schema order)
  C3  type default                (no source; the value is a guess)

Only C0/C1 are called certified.  The record always contains every mapped
field, because the BFCL scorer ignores extra arguments and a missing gold
argument is a miss.  No gold and no benchmark label is read here.
"""
from __future__ import annotations

import math
import re

TOKEN = re.compile(r"[A-Za-z0-9]+(?:[._:/+\-][A-Za-z0-9]+)*")
NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")
WORD_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
STOP = {
    "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with",
    "and", "or", "is", "are", "be", "as", "from", "that", "this", "it",
    "its", "value", "default", "defaults", "optional", "the", "which",
    "given", "using", "returns", "return", "should", "must", "number",
    "string", "integer", "type", "parameter", "argument", "field",
}
BOOL_TRUE = ("true", "yes", "include", "included", "with", "allow", "all",
             "positive", "ascending", "forward", "visible", "enabled")
BOOL_FALSE = ("false", "no", "exclude", "excluded", "without", "none",
              "deny", "negative", "descending", "backward", "hidden",
              "disabled", "not")


def _norm(s) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def _num(raw: str):
    s = str(raw).replace(",", "").replace("$", "").replace("%", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if abs(v - round(v)) < 1e-9 else v


def _tokens(text: str):
    return [(m.group(0).lower(), m.start(), m.end())
            for m in TOKEN.finditer(text)]


def _numbers(text: str):
    """Every numeric surface with its span and the unit word that follows."""
    toks = _tokens(text)
    out = []
    for m in NUM.finditer(text):
        v = _num(m.group(0))
        if v is None:
            continue
        # a digit buried inside a longer token is not a source ("2000" in "v2000")
        before = text[m.start() - 1] if m.start() else " "
        after = text[m.end()] if m.end() < len(text) else " "
        if before.isalnum() and before not in "$":
            continue
        if after.isalnum() and after not in "%":
            # "10cm": the number is a prefix of a unit-suffixed token
            pass
        unit = None
        for w, s, e in toks:
            if s >= m.end() and s - m.end() <= 1 and w.isalpha():
                unit = w
                break
        ctx_before = " ".join(w for w, s, e in toks if e <= m.start())[-60:]
        ctx_after = " ".join(w for w, s, e in toks if s >= m.end())[:60]
        out.append({"raw": m.group(0), "value": v, "start": m.start(),
                    "end": m.end(), "unit": unit,
                    "before": ctx_before, "after": ctx_after})
    return out


def _anchors(field: str, meta: dict, param: dict) -> list[str]:
    words = []
    for part in re.split(r"[_\W]+", field):
        if len(part) > 0:
            words.append(part.lower())
    desc = " ".join(str(x) for x in (
        meta.get("description"), param.get("description")) if x)
    for w in re.findall(r"[a-z]+", desc.lower()):
        if len(w) > 2 and w not in STOP:
            words.append(w)
    # de-duplicate, keep order, drop generic words
    seen, out = set(), []
    for w in words:
        if w in seen or w in {"value", "the", "of", "a", "an"}:
            continue
        seen.add(w)
        out.append(w)
    return out


def _enum_values(meta: dict, param: dict) -> list:
    vals = meta.get("enum") or param.get("enum")
    if vals:
        return [v for v in vals if v not in ("", None)]
    if "defaults to" in str(meta.get("description") or "").lower():
        m = re.search(r"defaults? to ['\"]?([\w -]+)", str(meta.get("description")), re.I)
        if m:
            return [m.group(1).strip()]
    return []


def _default_value(meta: dict, param: dict):
    if meta.get("default") is not None:
        return meta["default"]
    desc = " ".join(str(x) for x in (meta.get("description"),
                                    param.get("description")) if x)
    m = re.search(r"defaults?\s+(?:is|to)\s+['\"]?([-\w. ]+?)['\"]?"
                  r"(?:[.,;)]|$)", desc, re.I)
    if m:
        raw = m.group(1).strip()
        n = _num(raw)
        return n if n is not None else raw
    return None


def _type_default(base: str):
    return {"number": 0, "integer": 0, "boolean": False, "array": [],
            "object": {}, "keyword": ""}.get(base, "")


def _coerce(value, base: str):
    if base in ("number", "integer"):
        n = _num(value) if not isinstance(value, (int, float)) else value
        if n is None:
            try:
                n = float(WORD_NUM.get(str(value).lower()))
            except (TypeError, ValueError):
                return None
        return int(n) if base == "integer" and abs(n - round(n)) < 1e-9 else n
    if base == "boolean":
        if isinstance(value, bool):
            return value
        low = str(value).lower()
        if low in BOOL_TRUE:
            return True
        if low in BOOL_FALSE:
            return False
        return None
    if base == "array":
        if isinstance(value, list):
            return value
        return None
    if base == "object":
        return value if isinstance(value, dict) else None
    if base == "keyword":
        return str(value)
    return str(value)


PROPER_STOP = {"The", "A", "An", "This", "That", "These", "Those", "It", "I",
               "If", "For", "Find", "Get", "Calculate", "What", "Which",
               "How", "Please", "Given", "Using", "Return", "Predict",
               "Solve", "Compute", "Determine", "Estimate", "Check"}


def _proper_spans(text: str):
    """Capitalised entity-like spans with their start offsets, longest first."""
    out = []
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9&'.-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.-]*|of|the|in|on|de|la|del|and|river|rainforest|park|national)){0,5}", text):
        span = m.group(0).strip()
        first = span.split()[0] if span else ""
        if first in PROPER_STOP:
            continue
        if len(span) < 2:
            continue
        out.append((span, m.start()))
    # keep maximal non-overlapping spans, longest first
    out.sort(key=lambda x: (-len(x[0]), x[1]))
    keep = []
    for span, pos in out:
        if all(pos + len(span) <= p0 or pos >= p0 + len(s0) for s0, p0 in keep):
            keep.append((span, pos))
    return sorted(keep, key=lambda x: x[1])


def _semantic_string(text: str, field: str, meta: dict, param: dict):
    """A typed spelling of an entity/date/expression slot, or None."""
    low = text.lower()
    f = field.lower()
    spans = _proper_spans(text)
    if any(w in f for w in ("location", "city", "country", "region", "place")):
        for prep in ("from", "to", "in", "at", "near", "across", "of"):
            for span, pos in spans:
                pre = text[:pos].lower()
                if re.search(r"\b%s\s*$" % prep, pre):
                    return span
        if spans:
            return max(spans, key=lambda x: len(x[0]))[0]
    if any(w in f for w in ("team", "league", "player", "artist", "company",
                            "name", "author", "brand", "club", "driver")):
        if spans:
            return max(spans, key=lambda x: len(x[0]))[0]
    if f in ("season",):
        m = re.search(r"\b(spring|summer|fall|autumn|winter)\b", low)
        if m:
            return m.group(1)
    if "date" in f or f in ("day", "start", "end"):
        m = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if m:
            return m.group(0)
        m = re.search(r"\b(?:January|February|March|April|May|June|July|August|"
                      r"September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?"
                      r"(?:,?\s*\d{4})?", text)
        if m:
            return m.group(0)
    if "year" in f:
        m = re.search(r"\b(19|20)\d{2}\b", text)
        if m:
            return m.group(0)
    if any(w in f for w in ("function", "expression", "equation", "formula")):
        m = re.search(r"(?:y\s*=\s*)?([a-z]\s*(?:\^\s*\d+)?\s*(?:[+\-*/]\s*\d*\s*[a-z]?"
                      r"(?:\s*\^\s*\d+)?\s*)+)", text)
        if m:
            return m.group(1).strip()
    if "time" in f or "hour" in f:
        m = re.search(r"\b\d{1,2}\s*(?:am|pm)\b", low)
        if m:
            return m.group(0)
    return None


def _range_value(text: str):
    m = re.search(r"(?:between|from)\s+(-?\d+(?:\.\d+)?)\s+(?:and|to)\s+"
                  r"(-?\d+(?:\.\d+)?)", text, re.I)
    if m:
        return [_num(m.group(1)), _num(m.group(2))]
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    if m:
        return [_num(m.group(1)), _num(m.group(2))]
    return None


def bind(text: str, spec: dict, num_mode: str = "anchored"):
    """Bind every mapped field; returns (record, certificates).

    Numeric slots are assigned globally: every (anchor, number) pair is a
    weighted candidate and the highest-score pairs are taken first, so a
    field cannot steal a number that another field's anchor explains better.
    Remaining numbers are ordered residuals (C2), never certified (C1).
    """
    fields = spec.get("fields") or {}
    meta_all = spec.get("field_meta") or {}
    params = (spec.get("parameters") or {}).get("properties") or {}
    required = set((spec.get("parameters") or {}).get("required") or ())
    nums = _numbers(text)
    toks = _tokens(text)
    record, certs = {}, {}
    used = set()

    def mention_pos(anc):
        return [s for w, s, e in toks if w == anc]

    # ---- candidate pairs for numeric fields -----------------------------
    cand = []  # (score, field, number_index, why)
    for field, ftype in fields.items():
        base = str(ftype).split("@", 1)[0]
        if base not in ("number", "integer"):
            continue
        meta = meta_all.get(field) or {}
        param = params.get(field) or {}
        phrase = field.replace("_", " ").lower()
        anchors = [phrase] + [a for a in _anchors(field, meta, param) if a != phrase]
        # key = value is the strongest form and only needs the field name
        m = re.search(r"(?<![\w.])%s\s*=\s*(-?\d+(?:\.\d+)?)" % re.escape(field),
                      text, re.I)
        if m:
            v = _num(m.group(1))
            for i, n in enumerate(nums):
                if n["value"] == v:
                    cand.append((1000, field, i, "key_eq"))
                    break
        for anc in (anchors if num_mode == "anchored" else ()):
            for pos in mention_pos(anc):
                for i, n in enumerate(nums):
                    if n["end"] <= pos:
                        dist = len(text[n["end"]:pos].split())
                    elif n["start"] >= pos:
                        dist = len(text[pos:n["start"]].split())
                    else:
                        dist = 0
                    if dist <= 6:
                        bonus = 300 if anc == phrase else 0
                        cand.append((200 + bonus - 10 * dist, field, i,
                                     f"anchor:{anc}"))
    cand.sort(key=lambda c: (-c[0], c[1], c[2]))
    assigned = {}
    taken_nums = set()
    for score, field, i, why in cand:
        if field in assigned or i in taken_nums:
            continue
        assigned[field] = (nums[i]["value"], "C0", why)
        taken_nums.add(i)
    # start/end pairs must be ordered
    for f in list(assigned):
        if f.startswith("start") or f.endswith("_start"):
            other = f.replace("start", "end")
            if other in assigned and assigned[f][0] > assigned[other][0]:
                assigned[f], assigned[other] = assigned[other], assigned[f]
    # ordered residual over the numbers no anchor used
    residual = [i for i in range(len(nums)) if i not in taken_nums]
    ri = 0
    for field, ftype in fields.items():
        base = str(ftype).split("@", 1)[0]
        if base not in ("number", "integer") or field in assigned:
            continue
        if ri < len(residual):
            i = residual[ri]
            ri += 1
            assigned[field] = (nums[i]["value"], "C2", "ordered_residual")

    # ---- every field ----------------------------------------------------
    for field, ftype in fields.items():
        base = str(ftype).split("@", 1)[0]
        meta = meta_all.get(field) or {}
        param = params.get(field) or {}
        enum = _enum_values(meta, param)
        default = _default_value(meta, param)
        if field in assigned:
            value, cert, why = assigned[field]
        else:
            value, cert, why = None, "C3", "type_default"
        # C0/C1 for non-numeric slots
        if value is None and base in ("value", "keyword", "array", "boolean"):
            anchors = _anchors(field, meta, param)
            if base == "array":
                rv = _range_value(text)
                if rv is not None:
                    value, cert, why = rv, "C1", "range"
            if value is None and base == "boolean":
                low = text.lower()
                if any(re.search(r"\b%s\b" % w, low) for w in BOOL_FALSE):
                    value, cert, why = False, "C1", "polarity_negative"
                elif any(re.search(r"\b%s\b" % w, low) for w in BOOL_TRUE):
                    value, cert, why = True, "C1", "polarity_positive"
            if value is None and enum:
                nt = _norm(text)
                for ev in enum:
                    if _norm(ev) and re.search(r"\b%s\b" % re.escape(_norm(ev)), nt):
                        value, cert, why = ev, "C1", "enum"
                        break
            if value is None and any(w in field.lower()
                                     for w in ("unit", "currency", "measure")):
                m = re.search(r"\d[\d,.]*\s*(?:of\s+)?([a-z%$€£]+)", text, re.I)
                if m and m.group(1).lower() not in ("of", "the", "a", "an"):
                    value, cert, why = m.group(1), "C1", "unit_suffix"
            if value is None:
                sv = _semantic_string(text, field, meta, param)
                if sv is not None:
                    value, cert, why = sv, "C1", "semantic_spelling"
            if value is None:
                best = None
                for anc in anchors:
                    for pos in mention_pos(anc):
                        m = re.match(r"[^,.;:!?()\n]{0,40}", text[pos + len(anc):])
                        seg = (m.group(0) if m else "").strip()
                        seg = re.sub(r"^(?:\s*(?:=|:|is|of|equals|equal to)\s*)", "", seg, flags=re.I)
                        seg = re.split(r"\s+(?:and|with|for|in|on|at|to|from|by|using|given)\b", seg)[0].strip()
                        seg = re.split(r"[=:]", seg)[0].strip()
                        if seg and _norm(seg):
                            score = 100 - min(50, len(seg))
                            if best is None or score > best[0]:
                                best = (score, seg, f"anchor:{anc}")
                if best:
                    value, cert, why = best[1], "C0", best[2]
            if value is None and default is not None:
                value, cert, why = default, "C1", "declared_default"
        if value is None:
            value, cert, why = _type_default(base), "C3", "type_default"
        value = _coerce(value, base)
        if value is None:
            value, cert, why = _type_default(base), "C3", "coerce_failed"
        if base in ("number", "integer"):
            mn, mx = param.get("minimum"), param.get("maximum")
            if mn is not None and isinstance(value, (int, float)) and value < mn:
                value, cert, why = mn, "C1", "clamp_min"
            if mx is not None and isinstance(value, (int, float)) and value > mx:
                value, cert, why = mx, "C1", "clamp_max"
        record[field] = value
        certs[field] = {"level": cert, "why": why,
                        "required": field in required}
    date_fields = [f for f in record if "date" in f or f in ("start", "end")]
    if len(date_fields) == 2:
        a, b = date_fields
        if str(record[a]) > str(record[b]) and str(record[a])[:4].isdigit():
            record[a], record[b] = record[b], record[a]
            certs[a]["why"] += "+reordered"
            certs[b]["why"] += "+reordered"
    return record, certs
