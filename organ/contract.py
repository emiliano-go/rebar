"""Deterministic semantic contract for tiny-model command proposals.

The decoder proposes a canonical sentence; this module decides whether that
sentence is allowed to reach the replay gates. It is deliberately independent
of token probabilities and of the model: it checks command family, template
alignment and slot grounding before anything is replayed.

A proposal must preserve the user's request. The contract is intentionally
fail-closed: unknown family, ambiguous template, invented value, changed
number/time, dropped quantity or ungrounded slot all reject the proposal.
"""

from __future__ import annotations

from core_py.loud import fell_back as _fell_back
from dataclasses import dataclass
import re

from .hybrid import align, templates_from_specs
from . import grounding


@dataclass(frozen=True)
class TemplateInfo:
    template: str
    tool: str
    action: str | None
    source: str = "battery"


# The shipped battery templates are a closed, named family. Keep their action
# labels explicit: deriving them from prose at runtime would let the same
# sentence drift between families when a cue changes.
_BATTERY = {
    "add {a} to my shopping list": ("shopping", "add"),
    "what is on my shopping list": ("shopping", "query"),
    "mark {a} as bought": ("shopping", "mark_bought"),
    "remove {a} from my shopping list": ("shopping", "remove"),
    "i spent {n} dollars on {b}": ("expenses", "record"),
    "how much did i spend": ("expenses", "query"),
    "how much did i spend on {b}": ("expenses", "query"),
    "schedule a meeting with {p} on {d} at {t}": ("meetings", "schedule"),
    "what meetings do i have": ("meetings", "query"),
    "log my {m} dose at {t}": ("meds", "log"),
    "what meds did i take": ("meds", "query"),
    "add {bk} to my reading list": ("books", "add"),
    "what books am i reading": ("books", "query"),
    "remember that my {c} is {v}": ("facts", "remember"),
    "none": ("none", "none"),
}

# High-signal secret requests must never reach the model at all. This is a
# first line; the MCP/secret gate is a separate layer.
_SECRET_RE = re.compile(
    r"\b(password|passcode|passphrase|pin|secret|token|api[\s_-]?key|"
    r"credential|private\s+key|ssh\s+key|locker\s+code|door\s+code|"
    r"access\s+code|wifi\s+password|bank\s+password)\b", re.I)

_TOOL_CUES = {
    "shopping": (
        r"\bshopping\s+list\b", r"\bgrocer(?:y|ies)\b", r"\bshop\b",
        r"\bout\s+of\b", r"\bmark\b.*\bas\b", r"\b(bought|purchased)\b",
    ),
    "books": (r"\breading\s+list\b", r"\bbooks\b", r"\breading\b"),
    "expenses": (
        r"\bspen[dt]\b", r"\bspending\b", r"\bexpenses?\b", r"\bpaid\b",
        r"\bcost\b", r"\bdollars?\b", r"\bbucks?\b", r"\bmoney\s+went\s+out\b",
    ),
    "meetings": (
        r"\bmeetings?\b", r"\bschedule\b", r"\bcalendar\b",
        r"\b(?:see|meet)\s+(?!how\b|what\b|when\b|where\b|if\b|the\b)"
        r"[a-z]{2,}",
    ),
    "meds": (
        r"\bmeds?\b", r"\bmedication\b", r"\bmedicine\b", r"\bdose\b",
        r"\btook\b", r"\bpills?\b",
    ),
    "facts": (r"\bremember\s+that\b", r"\bremember\s+my\b"),
}

_REMOVE_RE = re.compile(r"\b(remove|delete|cross|drop|take\s+off|forget)\b",
                        re.I)
_MARK_RE = re.compile(r"\bmark\b.*\bas\b|\b(bought|purchased|check\s+off)\b",
                      re.I)
_QUERY_RE = re.compile(
    r"\b(what(?:'s|s)?|how\s+much|how\s+many|show|read|which|did\s+i|"
    r"do\s+i|total|summary|anything|left\s+to\s+buy)\b", re.I)
_SCHEDULE_RE = re.compile(r"\bschedule\b|\bmeeting\b|\bsee\b|\bmeet\b", re.I)
_REMEMBER_RE = re.compile(r"\bremember\b", re.I)
_LOG_RE = re.compile(r"\b(log|took|take\s+my)\b", re.I)
_ADD_RE = re.compile(
    r"\b(add|put|grab|need|note|toss|pick|get|out\s+of|spent|paid|cost|"
    r"blew|shelled|buy)\b", re.I)

_DIGIT_RE = re.compile(r"[a-z0-9:/]+")
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

_DYNAMIC_CACHE: dict[tuple, dict[str, TemplateInfo]] = {}


def _tokens(text):
    return re.findall(r"[a-z0-9:/]+", str(text or "").lower())


def _clip(text):
    return str(text or "").lower().strip()


def _is_secret(text):
    return bool(_SECRET_RE.search(_clip(text)))


def _near_any(text, words, k=1):
    toks = _tokens(text)
    return any(grounding.close_within(tok, word, k)
               for tok in toks for word in words)


def _tool_from_text(text):
    low = _clip(text)
    hits = [tool for tool, cues in _TOOL_CUES.items()
            if any(re.search(cue, low) for cue in cues)]
    if _near_any(low, ("remember", "store", "save"), 1) \
            and re.search(r"\b(?:this|that|my)\b", low) \
            and "facts" not in hits:
        hits.append("facts")
    if _near_any(low, ("queue", "queued"), 1) and "books" not in hits:
        hits.append("books")
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        # "add a book to my shopping list" names two nouns; refuse to guess
        # which family the request belongs to rather than picking by order.
        return None
    return None


def _action_hint(tool, text):
    low = _clip(text)
    if tool == "shopping":
        if _REMOVE_RE.search(low):
            return "remove"
        if _MARK_RE.search(low):
            return "mark_bought"
        if _QUERY_RE.search(low):
            return "query"
        if _ADD_RE.search(low):
            return "add"
        return None
    if tool == "expenses":
        if _QUERY_RE.search(low):
            return "query"
        if _ADD_RE.search(low) \
                or _near_any(low, ("dollar", "dollars", "buck", "bucks"), 2) \
                or re.search(r"\b\d+(?:[.,]\d+)?\b", low):
            return "record"
        return None
    if tool == "meetings":
        if _QUERY_RE.search(low):
            return "query"
        if _SCHEDULE_RE.search(low):
            return "schedule"
        return None
    if tool == "meds":
        if _QUERY_RE.search(low):
            return "query"
        if _LOG_RE.search(low):
            return "log"
        return None
    if tool == "books":
        if _QUERY_RE.search(low):
            return "query"
        if _ADD_RE.search(low) \
                or _near_any(low, ("queue", "queued"), 1):
            return "add"
        return None
    if tool == "facts":
        if _REMEMBER_RE.search(low) \
                or _near_any(low, ("remember", "store", "save"), 1):
            return "remember"
        return None
    return None


# A slot name is a hole in the sentence, not a word in it. "add {item} to my
# shopping list" was classified as a query because the noun "list" inside the
# literal tail matched the query cue, and a registry template whose action was
# "query" never appeared in the add family, so every repaired add sentence was
# refused by the contract gate. The cue is matched against what the template
# says with its slots removed.
_SLOT_RE = re.compile(r"\{[^}]*\}")


# A query template is a question: it opens with the question word. Matching
# the cue anywhere in the sentence read the noun "list" in "add {item} to my
# shopping list" as a query verb, so the add family had no template at all and
# every repaired add sentence was refused by the contract gate.
_QUERY_START = re.compile(
    r"^\s*(what|how\s+much|how\s+many|show|list|read|which|whose|"
    r"total|summary|anything|who|when|where)\b")


def _template_action(template):
    low = _SLOT_RE.sub(" ", _clip(template))
    if _clip(template) == "none":
        return "none"
    for action, cue in (
        ("remove", r"\b(remove|delete|cross|drop|forget)\b"),
        ("mark_bought", r"\bmark\b.*\bas\b|\b(bought|purchased)\b"),
        # anchored: see _QUERY_START above
        ("query", _QUERY_START.pattern),
        # "i took my aspirin" is a filing, not a query: meds hints "took" as
        # log, but the cue only knew the literal verb "log", so the repaired
        # sentence was refused as "no matching template"
        ("log", r"\blog\b|\bi\s+took\b"),
        ("schedule", r"\bschedule\b"),
        ("remember", r"\bremember\b"),
        ("record", r"\bi\s+spent\b|\b(spent|paid|cost)\b"),
        ("add", r"\b(add|put|grab|note|toss|pick)\b"),
    ):
        if re.search(cue, low):
            return action
    return None


def _spec_key(specs):
    return tuple(
        (str(s.get("name")), s.get("version"),
         hash(str(s.get("phrasing"))), hash(str(sorted((s.get("fields") or {}).items()))))
        for s in (specs or []) if isinstance(s, dict)
    )


def _dynamic_infos(specs):
    key = _spec_key(specs)
    hit = _DYNAMIC_CACHE.get(key)
    if hit is not None:
        return hit
    out = {}
    for spec in specs or []:
        if not isinstance(spec, dict) or not spec.get("name"):
            continue
        tool = str(spec["name"])
        try:
            templates = templates_from_specs([spec])
        except Exception:
            _fell_back()
            continue
        for template in templates:
            if template in _BATTERY or template in out:
                continue
            out[template] = TemplateInfo(
                template=template, tool=tool,
                action=_template_action(template), source="registry")
    if len(_DYNAMIC_CACHE) > 4:
        _DYNAMIC_CACHE.clear()
    _DYNAMIC_CACHE[key] = out
    return out


def template_infos(templates, specs=None):
    dynamic = _dynamic_infos(specs or [])
    out = []
    for template in templates or []:
        if template in _BATTERY:
            tool, action = _BATTERY[template]
            out.append(TemplateInfo(template, tool, action))
        elif template in dynamic:
            out.append(dynamic[template])
        elif template == "none":
            out.append(TemplateInfo(template, "none", "none"))
    return out


def allowed_templates(text, result, templates, specs=None):
    """Allowed command templates for this request, or None to abstain.

    This is the family gate that runs before decoding. It returns only the
    templates compatible with the deterministic tool/action signal, so the
    model cannot choose a different command family or target list.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    if _is_secret(text):
        return None
    result = result if isinstance(result, dict) else {}
    # Opt-in organ-model fusion (organ/fusion.py): the organ's dense retrieval
    # ranks the templates of the tool the turn named, across that tool's
    # actions, instead of the single action the deterministic hint chose. The
    # contract and copy gate still verify whatever the model proposes; this
    # only changes which grammar the proposal is decoded under.
    from . import fusion as _fusion
    if _fusion.on("route"):
        routed = _fusion.route_templates(text, templates, specs, result)
        if routed:
            return routed
    tool = result.get("tool")
    known = {info.tool for info in template_infos(templates, specs)}
    if not isinstance(tool, str) or tool not in known:
        tool = _tool_from_text(text)
    if tool not in known:
        return None
    action = _action_hint(tool, text)
    if action is None and isinstance(result.get("action"), str):
        action = result.get("action")
    if action is None:
        return None
    infos = template_infos(templates, specs)
    out = [i.template for i in infos
           if i.tool == tool and i.action == action]
    if action == "query" and tool == "shopping":
        # "what is on my shopping list" only; every query template for a
        # tool is already tagged above.
        pass
    return out or None


def _norm_number(text):
    """A canonical numeric value, or None when the string is not a number."""
    low = _clip(text).replace(",", "")
    low = re.sub(r"^(?:[$€£]\s*)", "", low)
    low = re.sub(r"\s*(?:dollars?|bucks?|usd)$", "", low)
    try:
        return ("num", float(low))
    except ValueError:
        pass
    parts = [p for p in re.split(r"[\s-]+", low) if p]
    if parts and all(p in _NUMBER_WORDS for p in parts):
        total = 0
        for p in parts:
            if p == "hundred":
                total = (total or 1) * 100
            else:
                total += _NUMBER_WORDS[p]
        return ("num", float(total))
    return None


def _numeric_tokens(text):
    out = set()
    for tok in _tokens(text):
        n = _norm_number(tok)
        if n is not None:
            out.add(n)
    return out


def _close(a, b):
    return grounding.close_within(a, b)


def _grounded(value, source_tokens, source_numbers):
    # Every token in the slot must come from the source, with the same typo
    # tolerance the copy gate uses. Multiplicities are checked too, so
    # "milk milk" cannot pass for a source that said "milk" once.
    return _grounded_claims(value, source_tokens, source_numbers) is not None


def _grounded_claims(value, source_tokens, source_numbers):
    """The source tokens one slot claims, or None when it is ungrounded.

    Each claimed entry is the source token the proposal token was read as:
    the token itself, the nearest source spelling inside the typo tolerance,
    or the source's own spelling of an equal number. The caller counts these
    across slots, so a value read out of another slot's words is visible.
    """
    toks = _tokens(value)
    if not toks:
        return None
    used = []
    for tok in toks:
        if tok in source_tokens:
            used.append(tok)
            continue
        num = _norm_number(tok)
        if num is not None and num in source_numbers:
            # Claim the source's own spelling of the number, so "2" against
            # "two" is one claim on one token rather than two different ones.
            used.append(next((o for o in source_tokens
                              if _norm_number(o) == num), tok))
            continue
        near = [o for o in source_tokens if _close(tok, o)]
        if near:
            used.append(near[0])
            continue
        return None
    for tok in set(used):
        if used.count(tok) > source_tokens.count(tok):
            return None
    return used


def slot_report(source, proposal, template):
    """R4-R7 as a structured report: one row per slot, first failure named.

    ``check_slots`` has always answered with the first failure and nothing
    about the slots that passed, which is enough to gate a proposal and not
    enough to tell a fused bundle *which* value failed and why. This is the
    same walk with the same early exit - the rows before the failure are the
    ones that passed - so the boolean path and the reported path cannot
    disagree. Returns::

        {"ok": bool, "reason": str|None, "template": str,
         "slots": [{"slot","value","ok","reason","claims"}],
         "checks": [{"name","ok","reason"}]}
    """
    report = {"ok": False, "reason": None, "template": template,
              "slots": [], "checks": []}

    def fail(reason, slot=None, value=None, claims=None):
        report["reason"] = reason
        if slot is not None:
            report["slots"].append({"slot": slot, "value": value, "ok": False,
                                    "reason": reason, "claims": claims or []})
        return report

    pair = align(proposal, [template])
    if pair is None:
        return fail("proposal does not align to template")
    _, values = pair
    # Use grammar's segmentation for slot names; fall back to positional names.
    try:
        from .grammar import _segments
        slots = [name for kind, name in _segments(template) if kind == "slot"]
    except Exception:
        _fell_back()
        slots = ["slot%d" % i for i in range(len(values))]
    src_tokens = _tokens(source)
    src_numbers = _numeric_tokens(source)
    # Numeric/time/date tokens in the source must survive somewhere in the
    # proposal. This catches 5pm -> 5:45pm and 25 -> 225 before replay.
    prop_numbers = _numeric_tokens(proposal)
    for n in src_numbers:
        ok = n in prop_numbers
        report["checks"].append({"name": "numbers", "ok": ok,
                                 "reason": None if ok else
                                 "source number/digit changed or dropped"})
        if not ok:
            return fail("source number/digit changed or dropped")
    claims = []
    for slot, value in zip(slots, values):
        value = str(value).strip()
        if not value:
            return fail("empty slot %s" % slot, slot, value)
        used = _grounded_claims(value, src_tokens, src_numbers)
        if used is None:
            return fail("ungrounded slot %s" % slot, slot, value)
        claims.extend(used)
        # Time/date-like slots must preserve token order as well as presence.
        if slot in {"t", "time", "d", "date"}:
            vt = _tokens(value)
            it = iter(src_tokens)
            if not all(any(tok == x or grounding.close_within(tok, x)
                           for x in it) for tok in vt):
                return fail("slot %s reordered or altered" % slot, slot, value)
        report["slots"].append({"slot": slot, "value": value, "ok": True,
                                "reason": None, "claims": list(used)})
    # Joint budget (organ/fusion.py): each slot alone is grounded, but two
    # slots may be reading the same word. "my wifi" has one "wifi", so
    # "wifi is wifi" spends it twice - the fields disagree and neither the
    # per-slot check above nor the copy gate can see it. A word the source
    # really repeated ("my a is a") has the budget for both.
    from . import fusion as _fusion
    if _fusion.on("budget"):
        spent = {}
        for tok in claims:
            spent[tok] = spent.get(tok, 0) + 1
        for tok, n in spent.items():
            ok = not (n > 1 and n > src_tokens.count(tok))
            report["checks"].append({"name": "budget:%s" % tok, "ok": ok,
                                     "reason": None if ok else
                                     "slots share %r but the source says it "
                                     "once" % tok})
            if not ok:
                return fail("slots share %r but the source says it once"
                            % tok)
    report["ok"] = True
    return report


def check_slots(source, proposal, template):
    """R4-R7: ground every slot and preserve numeric/time/date values."""
    report = slot_report(source, proposal, template)
    return report["ok"], report["reason"], []


def verify_proposal(source, proposal, allowed):
    """Validate a final proposal against the family-scoped template list.

    Returns a JSON-serialisable verdict. ``ok`` is false for any ambiguity,
    misalignment, ungrounded slot or changed numeric/time value.
    """
    if not isinstance(proposal, str) or not proposal.strip():
        return {"ok": False, "reason": "empty proposal", "template": None,
                "family": None}
    allowed = list(allowed or [])
    if not allowed:
        return {"ok": False, "reason": "no allowed templates", "template": None,
                "family": None}
    matches = []
    for template in allowed:
        if template == "none":
            if proposal.strip().lower() == "none":
                matches.append(template)
            continue
        if align(proposal, [template]) is not None:
            matches.append(template)
    if not matches:
        return {"ok": False, "reason": "no matching template", "template": None,
                "family": None}
    if len(matches) > 1:
        # Battery and registry-derived templates can share one shape with
        # different placeholder names (remove {a}... vs remove {item}...).
        # Same shape under the already family-filtered shortlist is not a
        # semantic ambiguity; different shapes prefer the template with more
        # fixed literals (the battery "i spent {n} dollars on {b}" beats a
        # looser "i spent {amount} on {item}"). A tie between different
        # shapes is still ambiguous and abstains.
        shapes = {re.sub(r"\{[^}]+\}", "{}", t) for t in matches}
        if len(shapes) != 1:
            try:
                from .grammar import _segments
                scored = []
                for t in matches:
                    lit = sum(len(text) for kind, text in _segments(t)
                              if kind == "lit")
                    scored.append((lit, t))
                scored.sort(reverse=True)
                if len(scored) > 1 and scored[0][0] == scored[1][0]:
                    return {"ok": False, "reason": "ambiguous template",
                            "template": None, "family": None}
                matches = [scored[0][1]]
            except Exception:
                _fell_back()
                return {"ok": False, "reason": "ambiguous template",
                        "template": None, "family": None}
    template = matches[0]
    if template == "none":
        return {"ok": True, "reason": None, "template": template,
                "family": "none.none"}
    ok, why, repairs = check_slots(source, proposal, template)
    tool, action = _BATTERY.get(template, ("", None))
    return {"ok": ok, "reason": why, "template": template,
            "family": "%s.%s" % (tool, action), "slot_repairs": repairs}
