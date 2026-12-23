"""Identifier-shaped argument binding and value plausibility.

The extractor is lexical: it reads a value when the sentence repeats the
parameter's anchor word ("reservation id EHGLP3").  Two things it cannot do
are general enough to live here rather than in one adapter:

* **identifier binding** - people write the value beside the entity instead
  of beside the parameter ("order #W2378156", "I'm emma_kim_9957"), and an
  id has a shape of its own (a hash prefix, an upper-case code, a handle with
  digits, an email).  ``bind_identifiers`` matches those literals to ``*_id``
  parameters by entity proximity, never across entities and never on a tie.
* **plausibility and shaping** - a lexical extractor can return the anchor
  word itself ("the order id" -> ``order_id="id"``) or stuff a clause into an
  id field.  ``plausible_value`` rejects what cannot be that parameter and
  ``shape_value`` normalizes what can (a first name is one word, a zip is its
  digits, an email is the address inside the sentence).

Nothing here knows a domain: entity words come from the parameter's own
name, and the only vocabularies are shapes (what an identifier looks like).
"""
from __future__ import annotations

import re

#: Literal shapes a tool argument can be: an identifier is written the way
#: the domain writes it, not the way the parameter is spelled.
ID_PATTERNS = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("hash", re.compile(r"#[A-Za-z0-9]+")),
    ("snake", re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")),
    ("upper", re.compile(r"\b[A-Z][A-Z0-9]{3,}\b")),
    ("phone", re.compile(r"\b\+?\d[\d ()-]{8,}\d\b")),
)
ID_EXCLUDE = (
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d+(?:\.\d+)?$"),
)

#: Words that are never an argument value on their own: they are grammar, or
#: the name of the thing being asked for rather than the thing.
FILLER = frozenset("""
id ids the a an this that these those user said please number order reservation
email date amount item items new old value field parameter tool call
""".split())

_SKIP_ENTITY = frozenset({"id", "ids", "number", "no", "code", "ref",
                          "reference"})


def identifier_candidates(text: str, exclude=()) -> list[tuple[str, int, str]]:
    """Identifier-shaped literals with their position, deduplicated.

    ``exclude`` is a set of lower-case words that are not identifiers even
    when they look like one - a registered tool name, for instance, since
    "[transfer_to_human_agents result]" is a tool, not an id the user gave.
    """
    excluded = {str(x).lower() for x in exclude or ()}
    out, seen = [], set()
    for kind, rx in ID_PATTERNS:
        for m in rx.finditer(text or ""):
            value = m.group(0)
            if any(x.match(value) for x in ID_EXCLUDE):
                continue
            if kind == "snake" and not (len(value) >= 8 or
                                       re.search(r"\d", value)):
                continue
            low = value.lower()
            if low in seen or low in excluded:
                continue
            seen.add(low)
            out.append((value, m.start(), kind))
    return out


def candidate_score(arg: str, kind: str, value: str, pos: int, text: str,
                    n_missing_ids: int = 0, n_cands: int = 0) -> float:
    """How well one literal fits one parameter, from names and position."""
    words = [w for w in arg.lower().split("_") if w]
    entity = [w for w in words if w not in _SKIP_ENTITY]
    score = 0.0
    if kind == "email" and "email" in words:
        score += 6
    if kind == "phone" and ("phone" in words or "number" in words):
        score += 5
    if arg.lower().endswith(("_id", "_ids")) or words[-1:] in (["id"], ["ids"]):
        score += 1
        # The entity word has to stand beside the literal, not merely
        # somewhere in the sentence: "cancel my reservation" plus a user id
        # from an earlier result is not a reservation id.
        before = (text or "")[max(0, pos - 45):pos].lower()
        after = (text or "")[pos + len(value):pos + len(value) + 30].lower()
        near = any(re.search(r"\b%s\b" % re.escape(w), before)
                   or re.search(r"\b%s\b" % re.escape(w), after)
                   for w in entity)
        if not near:
            # "my id is ...": the parameter word may be absent while the
            # sentence still labels the literal as an identifier.
            near = any(re.search(r"\b(?:id|ids|account|number|no)\b", side)
                       for side in (before, after))
        if near:
            score += 3
        if kind == "hash":
            score += 1
        if kind == "snake":
            score += 1
    return score


def bind_identifiers(fields: dict, values: dict, text: str,
                     exclude=(), meta: dict | None = None) -> list[str]:
    """Fill empty ``*_id`` fields from identifier literals in the text.

    ``fields`` is the tool's field declaration (field -> type string),
    ``values`` the already-bound fields (mutated in place), ``meta`` an
    optional field -> JSON Schema fragment for shaping.  Returns the fields
    that were filled.  A tie is never resolved by guessing: an ambiguous
    literal leaves the field empty for the caller to ask about.
    """
    if not fields or not text:
        return []
    missing = [f for f in fields if f not in values or values[f] in (None, "")]
    if not missing:
        return []
    cands = identifier_candidates(text, exclude=exclude)
    if not cands:
        return []
    meta = meta or {}
    used = {str(v).lower() for v in values.values() if v is not None}
    missing_ids = [f for f in missing
                   if f.lower().endswith(("_id", "_ids"))
                   or f.lower() in ("id", "ids")]
    filled = []
    for name in missing:
        best, best_score, tie = None, 0.0, False
        for value, pos, kind in cands:
            if value.lower() in used:
                continue
            score = candidate_score(name, kind, value, pos, text,
                                    len(missing_ids), len(cands))
            if score > best_score:
                best, best_score, tie = value, score, False
            elif score == best_score and score > 0:
                tie = True
        if best is None or best_score < 3 or tie:
            continue
        values[name] = shape_value(name, best, meta.get(name))
        used.add(best.lower())
        filled.append(name)
    return filled


def shape_value(arg: str, value, meta: dict | None = None):
    """Normalize a bound value to the form its parameter name declares.

    A first name is one word, a last name is the last word, a zip code is its
    digits, an email is the address inside the sentence.  Name-level rules
    about the argument, not about a domain.
    """
    low = str(arg).lower()
    if not isinstance(value, str) or not value.strip():
        return value
    text = value.strip()
    if low.endswith("first_name"):
        return text.split()[0]
    if low.endswith("last_name"):
        return text.split()[-1]
    if "zip" in low or "postal" in low:
        m = re.search(r"\d{3,10}", text)
        return m.group(0) if m else text
    if "email" in low:
        m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
        return m.group(0) if m else text
    if "phone" in low:
        m = re.search(r"\+?\d[\d ()-]{7,}\d", text)
        return m.group(0).strip() if m else text
    return value


def plausible_value(arg: str, meta: dict, value) -> bool:
    """Whether a bound value could really be this parameter.

    An implausible value is treated as missing by the caller: a call made
    with it is not a wrong answer, it is a wrong action against the
    database.
    """
    low = str(arg).lower()
    meta = meta if isinstance(meta, dict) else {}
    ty = meta.get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if str(x).lower() != "null"), None)
    ty = str(ty or "").lower()
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in FILLER:
            return False
        if "email" in low:
            return bool(re.fullmatch(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))
        if ty in ("number", "integer"):
            return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", text))
        if low.endswith(("_id", "_ids")) or low in ("id", "ids"):
            if len(text.split()) > 1:
                return False       # a clause is not an identifier
            return bool(re.search(r"\d", text)) or len(text) >= 5
        return True
    if isinstance(value, list):
        if not value:
            return False
        items = meta.get("items")
        elem = items if isinstance(items, dict) else {"type": "string"}
        return all(plausible_value(arg, elem, x) for x in value[:12])
    if isinstance(value, dict):
        return bool(value)
    return True
