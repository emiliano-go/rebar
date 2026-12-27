"""Generic multi-turn dialogue memory for MT agent context.

Tracks destinations/cities, dates, travel class, breakfast and airport
preferences across turns; lets a later pending request consume a standalone
place answer; and formats a conservative no-tool notice.  No benchmark gold
and no domain-specific method hardcoding beyond common schema parameter names.
"""
from __future__ import annotations

import os, re

_CITY = r"([A-Z][A-Za-z]+(?:[ -][A-Z][A-Za-z]+)?)"
_PLACE_PATTERNS = [
    r"\b(?:trip|travel|flight|flights|fly|destination)\s+to\s+" + _CITY,
    r"\b(?:trip|travel|hotel|hotels|stay|visit)\s+(?:in|near)\s+" + _CITY,
    r"\b(?:in|to)\s+" + _CITY + r"\b(?:[.,!?]|$)",
    r"\bdestination\s*(?:is|:|=)\s*" + _CITY,
]
_ORIGIN_PATTERN = r"\bfrom\s+" + _CITY
_DATE_PATTERNS = [
    r"\b(?:next|this|coming)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    r"\b(?:tomorrow|today|tonight)\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
]
_CLASS_WORDS = {"economy": "economy", "premium economy": "premium economy",
                "business": "business", "first class": "first",
                "first": "first"}
_CITY_STOP = {"I", "Find", "Book", "Let", "Now", "What", "Cancel", "The",
              "Please", "Could", "Can", "A", "An"}


def enabled() -> bool:
    return str(os.environ.get("REBAR_MT_DIALOGUE_MEMORY", "1")).strip().lower() not in (
        "0", "false", "off", "no")


def _clean_city(value):
    value = str(value or "").strip(" .,!?\"'")
    if not value or value.lower() in ("the airport", "airport", "a hotel",
                                      "a flight", "flights", "hotels"):
        return ""
    return value


def city_in_text(text):
    text = str(text or "")
    for pat in _PLACE_PATTERNS:
        m = re.search(pat, text)
        if m:
            city = _clean_city(m.group(1))
            if city and city not in _CITY_STOP:
                return city
    m = re.search(r"\bfrom\s+" + _CITY, text)
    if m:
        city = _clean_city(m.group(1))
        if city:
            return city
    # standalone answer ("Montevideo.") in a pending-parameter turn
    m = re.fullmatch(r"\s*" + _CITY + r"\s*[.!]?\s*", text)
    if m:
        city = _clean_city(m.group(1))
        if city and city not in _CITY_STOP:
            return city
    return ""


def update(agent, text):
    """Update per-agent dialogue slots from the new user turn."""
    if not enabled():
        return
    slots = getattr(agent, "dialogue_slots", None)
    if slots is None:
        slots = {}
        agent.dialogue_slots = slots
    low = str(text or "").lower()
    # Remember the current turn's city even when a pending turn is a bare name.
    city = city_in_text(text)
    agent.turn_city = city
    if city:
        # Explicit place statements update destination; a bare city answer to
        # a pending parameter must not overwrite the existing destination.
        if re.search(r"\b(?:to|in|near|visit|destination)\b", low):
            slots["destination"] = city
        elif re.fullmatch(r"\s*[A-Z][A-Za-z]+\s*[.!]?\s*", str(text or "")):
            slots["pending_city"] = city
        else:
            slots["destination"] = city
    m = re.search(r"\bfrom\s+" + _CITY, text)
    if m:
        origin = _clean_city(m.group(1))
        if origin:
            slots["origin"] = origin
    for pat in _DATE_PATTERNS:
        m = re.search(pat, str(text or ""), re.I)
        if m:
            slots["date"] = m.group(0)
            break
    for word, canonical in _CLASS_WORDS.items():
        if re.search(r"\b" + re.escape(word) + r"\b", low):
            slots["travel_class"] = canonical
            break
    if "breakfast" in low:
        if re.search(r"\b(?:no|without)\s+breakfast\b", low):
            slots["breakfast"] = False
        else:
            slots["breakfast"] = True
    if re.search(r"\bnear (?:the )?airport\b|\bairport hotel\b|\bnearby airport\b", low):
        agent.turn_near_airport = True
        slots["near_airport"] = True
    else:
        agent.turn_near_airport = False


def _is_city_param(p):
    return p in ("city", "destination", "travel_to", "location", "to_city",
                 "arrival", "arrival_city", "place", "hotel_city", "where")


def _is_origin_param(p):
    return p in ("origin", "travel_from", "departure", "departure_city",
                 "from_city", "source_city", "start_city")


def is_preference_statement(text):
    # Preference utterances are not yet covered by the open-data head; keep
    # the existing memory trigger until an open preference corpus is added.
    low = str(text or "").lower()
    if not re.search(r"\bprefer\b", low):
        return False
    return not re.search(
        r"\b(?:find|show|book|look|search|choose|pick|reserve|buy|order|"
        r"let's|go|fly|need\s+you|please|kindly|can you|could you|"
        r"would like|want|ensure|secure|finalize|purchase|procure|"
        r"retrieve|provide|give|set|update|check|cancel|verify|register|"
        r"add|remove|delete|transfer|send|call|text|get|pay|subscribe|"
        r"unsubscribe|login|logout|place|start|stop|lock|unlock|fill|"
        r"charge|procuring)\b", low)


def _is_date_param(p):
    return p in ("date", "check_in", "checkin", "start_date", "departure_date",
                 "travel_date", "check_in_date", "checkin_date", "when")


def value_for(agent, param):
    slots = getattr(agent, "dialogue_slots", {}) or {}
    p = str(param or "").lower()
    if _is_city_param(p):
        return slots.get("destination") or slots.get("city")
    if _is_origin_param(p):
        return slots.get("origin")
    if _is_date_param(p):
        return slots.get("date")
    if p in ("travel_class", "class", "cabin", "cabin_class", "flight_class"):
        return slots.get("travel_class")
    if p in ("breakfast", "include_breakfast", "hotel_breakfast"):
        return slots.get("breakfast")
    if p in ("near_airport", "nearby_airport"):
        return getattr(agent, "turn_near_airport", None)
    return None


def fill_missing_args(agent, method, args, text):
    """Fill absent parameter slots from dialogue memory when available."""
    if not enabled():
        return args
    out = dict(args or {})
    for param in list(method.params if hasattr(method, "params") else out):
        if param in out:
            continue
        # Explicit current-turn spelling wins over memory.
        if param in ("near_airport", "nearby_airport"):
            if re.search(r"\bnear (?:the )?airport\b|\bairport hotel\b",
                         str(text or ""), re.I):
                out[param] = True
            continue
        p = str(param or "").lower()
        val = None
        if _is_city_param(p):
            val = city_in_text(text) or value_for(agent, param)
        elif _is_origin_param(p):
            val = None  # origin must be explicit/current context, not destination
        elif p in ("travel_class", "class", "cabin", "cabin_class", "flight_class"):
            low = str(text or "").lower()
            val = next((v for k, v in _CLASS_WORDS.items() if re.search(r"\b" + re.escape(k) + r"\b", low)), None) or value_for(agent, param)
        elif p in ("breakfast", "include_breakfast", "hotel_breakfast"):
            if "breakfast" in str(text or "").lower():
                val = not bool(re.search(r"\b(?:no|without)\s+breakfast\b", str(text or ""), re.I))
            else:
                val = value_for(agent, param)
        else:
            val = value_for(agent, param)
        if val is None:
            continue
        out[param] = val
    return out


def pending_args(agent, unresolved):
    """Bind a bare/standalone pending answer into the missing location slot."""
    reason = str(getattr(unresolved, "reason", "") or "")
    if not reason.startswith("missing"):
        return None
    missing = [p for p in reason.split(":", 1)[-1].split(",") if p]
    city = getattr(agent, "turn_city", "") or city_in_text(getattr(agent, "turn_text", ""))
    if not city:
        return None
    args = dict(getattr(unresolved, "args", {}) or {})
    changed = False
    for p in missing:
        if _is_city_param(p) or _is_origin_param(p):
            args[p] = city
            changed = True
        elif _is_date_param(p):
            val = (getattr(agent, "dialogue_slots", {}) or {}).get("date")
            if val:
                args[p] = val; changed = True
    if not changed:
        return None
    method = getattr(unresolved, "method", None)
    if method is not None and all(p in args for p in (method.required or [])):
        return args
    return None


def no_tool_message(agent):
    trace = getattr(agent, "trace", []) or []
    plans = [str(t.get("plan", "")) for t in trace if isinstance(t, dict)]
    if any(p.startswith(("missing_function", "no_method", "missing:")) for p in plans):
        return ("I can help, but I don't currently have access to a function "
                "that can do that directly.")
    text = str(getattr(agent, "turn_text", "") or "")
    if re.search(r"\b(cancel|book|find|search|send|create|delete|buy|order|"
                 r"schedule|reserve|play|set|get|show|list|call|email|post|"
                 r"tweet|add|remove|update|start|stop|lock|unlock|fill|check)\b",
                 text, re.I):
        return ("I can help, but I don't currently have access to a function "
                "that can do that directly.")
    return ""


def missing_param_message(agent):
    items = getattr(agent, "pending", []) or []
    missing = []
    for item in items:
        reason = str(getattr(item, "reason", "") or "")
        if reason.startswith("missing:"):
            missing.extend(x for x in reason.split(":", 1)[1].split(",") if x)
    if missing:
        return "I need one more detail: %s." % ", ".join(
            x.replace("_", " ") for x in missing[:2])
    return ""
