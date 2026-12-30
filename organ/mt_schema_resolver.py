"""Schema-driven tool selection and argument resolution for multi-turn calls.

This module is additive and benchmark-agnostic: every decision comes from the
offered function schemas, the user query, and typed values recorded from prior
executed calls.  It never reads BFCL episodes or gold calls.

Selection confidence is calibrated on non-frozen synthetic development rows,
not on the frozen generalization suite.  Keep the constants below fixed unless
a new calibration set is documented.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import ast
import math
import re
from typing import Any

try:  # ValueStore's field-to-kind mapping is the typed index contract.
    from organ.mt_values import _kind_for_field
except Exception:  # pragma: no cover
    _fell_back()
    def _kind_for_field(name):
        return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")

_STOP = {
    "a", "an", "the", "of", "to", "for", "on", "in", "at", "by", "with",
    "from", "and", "or", "is", "are", "be", "this", "that", "these", "those",
    "it", "its", "can", "could", "would", "please", "me", "my", "you", "your",
    "i", "we", "do", "does", "did", "action", "use", "using", "set", "let",
    "need", "want", "would", "should", "help", "now", "here", "there",
    "specific", "given", "all", "any", "some", "new", "current", "belongs",
    "function", "tool", "description", "api", "call", "calls",
}
_ID_RE = re.compile(r"\b(?:id|identifier|uuid|reference|token|key|code)\b", re.I)
_ENTITY_STOP = _STOP | {
    "id", "identifier", "returned", "retrieved", "posted", "newly", "placed",
    "cancelled", "cancel", "get", "retrieve", "comment", "comments", "where",
    "users", "mentioned", "value", "optional", "required", "data", "info",
    "information", "details", "detail", "result", "response", "specified",
    "provided",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if t not in _STOP and len(t) > 1}


def _strip_boilerplate(text: str) -> str:
    text = str(text or "")
    marker = "Tool description:"
    if marker in text:
        text = text.split(marker, 1)[1]
    return re.sub(r"\s+", " ", text).strip()


def _schema_text(method) -> str:
    parts = [_strip_boilerplate(getattr(method, "description", ""))]
    for name, prop in (getattr(method, "properties", {}) or {}).items():
        parts.append(str(name).replace("_", " "))
        if isinstance(prop, dict):
            parts.append(str(prop.get("description") or ""))
    return " ".join(parts)


def _strip_query_literals(text: str) -> str:
    text = re.sub(r"['\"][^'\"]*['\"]", " ", str(text or ""))
    text = re.sub(r"\b\w+\s*=\s*[^,.;\s]+", " ", text)
    text = re.sub(r"\b\w+\s*=\s*\[[^\]]*\]", " ", text)
    text = re.sub(r"\b-?\d+(?:\.\d+)?\b", " ", text)
    return text


def rank_methods(query: str, catalogue: dict):
    """Rank offered tools by IDF-weighted schema/query token overlap."""
    methods = [m for m in (catalogue or {}).values()
               if getattr(m, "name", "")]
    if not methods:
        return []
    q_tokens = _tokens(_strip_query_literals(query))
    if not q_tokens:
        return []
    texts = {id(m): _tokens(_schema_text(m)) for m in methods}
    # IDF is computed only over the offered schemas for this row.
    all_tokens = set(q_tokens)
    for toks in texts.values():
        all_tokens |= toks
    df = {token: 0 for token in all_tokens}
    for toks in texts.values():
        for token in toks:
            df[token] += 1
    n = len(methods)
    idf = {token: math.log((n + 1) / (count + 0.5)) + 1.0
           for token, count in df.items()}
    q_weight = sum(idf[t] for t in q_tokens)

    scored = []
    for method in methods:
        toks = texts[id(method)]
        covered = toks & q_tokens
        if not toks or not covered:
            continue
        tool_cov = sum(idf[t] for t in covered) / max(
            1e-9, sum(idf[t] for t in toks))
        query_cov = sum(idf[t] for t in covered) / max(1e-9, q_weight)
        score = 0.5 * (tool_cov + query_cov)
        scored.append((score, tool_cov, query_cov, method))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def select_method(query: str, catalogue: dict, *,
                  min_coverage: float = 0.5,
                  min_margin: float = 0.2,
                  min_score: float = 0.55):
    """Return the one high-confidence tool, or None.

    Calibrated on non-frozen synthetic dev rows.  The constants are fixed and
    must not be tuned against the frozen generalization suite.
    """
    scored = rank_methods(query, catalogue)
    if not scored:
        return None
    top = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    margin = (top[0] - second) / top[0] if top[0] > 0 else 0.0
    # Query content coverage is the calibrated gate.  Tool-text coverage is
    # a score component only: rich schemas have many parameter descriptions
    # that a short but unambiguous query should not be required to repeat.
    if top[2] < min_coverage:
        return None
    if top[0] < min_score or margin < min_margin:
        return None
    return top[3]


def _literal_at(text: str, start: int):
    """Parse one Python-like literal beginning at/after ``start``."""
    s = str(text or "")[start:].lstrip()
    if not s:
        return None, start
    leading = len(text) - len(text.lstrip()) if start == 0 else 0
    if s[0] in ("'", '"'):
        quote = s[0]
        i = 1
        escaped = False
        while i < len(s):
            ch = s[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                i += 1
                break
            i += 1
        seg = s[:i]
        try:
            return ast.literal_eval(seg), start + leading + i
        except Exception:
            _fell_back()
            return None, start
    if s[0] in "[{(":
        pairs = {"[": "]", "{": "}", "(": ")"}
        stack = []
        quote = None
        escaped = False
        i = 0
        while i < len(s):
            ch = s[i]
            if quote:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            elif ch in ("'", '"'):
                quote = ch
            elif ch in pairs:
                stack.append(pairs[ch])
            elif stack and ch == stack[-1]:
                stack.pop()
                if not stack:
                    i += 1
                    break
            i += 1
        if stack:
            return None, start
        seg = s[:i]
        try:
            return ast.literal_eval(seg), start + leading + i
        except Exception:
            _fell_back()
            return None, start
    match = re.match(r"[-+]?\d+(?:\.\d+)?|true|false|none|[^\s,.;]+",
                     s, re.I)
    if not match:
        return None, start
    raw = match.group(0)
    try:
        value = ast.literal_eval(raw)
    except Exception:
        _fell_back()
        low = raw.lower()
        if low == "true":
            value = True
        elif low == "false":
            value = False
        elif low == "none":
            value = None
        else:
            value = raw
    return value, start + leading + len(raw)


def _coerce(value: Any, prop: dict) -> Any:
    typ = str((prop or {}).get("type") or "any").lower()
    if value is None:
        return None
    if typ in ("string", "str", "text"):
        return value if isinstance(value, str) else str(value)
    if typ in ("integer", "int"):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        try:
            return int(value)
        except Exception:
            _fell_back()
            return None
    if typ in ("number", "float", "double"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        try:
            return float(value)
        except Exception:
            _fell_back()
            return None
    if typ in ("boolean", "bool"):
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        return None
    if typ == "array":
        return value if isinstance(value, list) else None
    if typ == "object":
        return value if isinstance(value, dict) else None
    return value


def extract_named_args(text: str, method) -> dict:
    """Read explicit ``param=value`` / ``param to value`` assignments."""
    out = {}
    for param, prop in (getattr(method, "properties", {}) or {}).items():
        pattern = r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])\s*(?:=|:|is|to)\s*" % (
            re.escape(str(param)).replace("_", "[_ ]?"))
        for match in re.finditer(pattern, str(text or ""), re.I):
            value, _end = _literal_at(text, match.end())
            if value is None:
                continue
            value = _coerce(value, prop if isinstance(prop, dict) else {})
            if value is not None:
                out[param] = value
    return out


def _value_type_ok(value: Any, prop: dict) -> bool:
    typ = str((prop or {}).get("type") or "any").lower()
    if value is None:
        return False
    if typ in ("string", "str", "text"):
        return isinstance(value, str)
    if typ in ("integer", "int"):
        return isinstance(value, int) and not isinstance(value, bool)
    if typ in ("number", "float", "double"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if typ in ("boolean", "bool"):
        return isinstance(value, bool)
    if typ == "array":
        return isinstance(value, list)
    if typ == "object":
        return isinstance(value, dict)
    return True


def _entity_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", str(text or "").lower())
            if len(t) >= 3 and t not in _ENTITY_STOP}


def _response_field_desc(method, field_path: str) -> str:
    spec = getattr(method, "response", None) or {}
    path = re.sub(r"\[\d+\]", "", str(field_path or ""))
    for piece in [p for p in path.split(".") if p]:
        if not isinstance(spec, dict):
            return ""
        props = spec.get("properties")
        if isinstance(props, dict) and piece in props:
            spec = props.get(piece) or {}
        else:
            return ""
    return str(spec.get("description") or "") if isinstance(spec, dict) else ""


def _candidate_entries(agent) -> list:
    values = getattr(agent, "values", None)
    entries = list(getattr(values, "entries", []) or [])
    # Newest first, call-produced values before environment fallbacks.
    entries.sort(key=lambda e: (0 if getattr(e, "source", "") == "call" else 1,
                                -int(getattr(e, "seq", 0) or 0)))
    return entries


def resolve_value(agent, method, param: str):
    """Resolve one required parameter from the typed result/argument index."""
    prop = (getattr(method, "properties", {}) or {}).get(param) or {}
    if not isinstance(prop, dict):
        prop = {}
    entries = _candidate_entries(agent)
    if not entries:
        return None
    param_key = re.sub(r"[^a-z0-9]+", "_", str(param).lower()).strip("_")
    mapped = _kind_for_field(param)

    # Exact parameter/field kind wins, newest first.
    for entry in entries:
        if not _value_type_ok(getattr(entry, "value", None), prop):
            continue
        kind = re.sub(r"[^a-z0-9]+", "_",
                      str(getattr(entry, "kind", "")).lower()).strip("_")
        if kind in (param_key, mapped):
            return entry.value
        # ValueStore maps some argument names to a canonical kind.
        if kind == re.sub(r"[^a-z0-9]+", "_", mapped).strip("_"):
            return entry.value

    # Entity-gated ID chain: a generic result `id` may feed `<entity>_id`
    # only when the producer's response field and the target parameter name
    # the same entity in their schema descriptions.
    if str(param).lower().endswith("_id"):
        target_tokens = _entity_tokens(getattr(method, "param_desc", lambda _: "")(param))
        if target_tokens:
            catalogue = getattr(agent, "catalogue", {}) or {}
            for entry in entries:
                if not _value_type_ok(getattr(entry, "value", None), prop):
                    continue
                kind = str(getattr(entry, "kind", "")).lower()
                if kind not in ("id",) and not kind.endswith("_id"):
                    continue
                producer = catalogue.get(str(getattr(entry, "producer", "")))
                if producer is None:
                    continue
                field_desc = _response_field_desc(
                    producer, getattr(entry, "field", "") or "")
                shared = target_tokens & _entity_tokens(field_desc)
                if shared:
                    return entry.value
    return None


def plan_turn_info(agent, query: str):
    """Return ``(calls, info)`` without changing resolver behavior."""
    method = select_method(query, getattr(agent, "catalogue", {}) or {})
    if method is None:
        return None, {"selector": False, "method": "", "plan": False,
                      "missing": []}
    args = extract_named_args(query, method)
    missing = []
    for param in getattr(method, "required", []) or []:
        if args.get(param) in (None, "", [], {}):
            value = resolve_value(agent, method, param)
            if value is not None:
                args[param] = value
    for param in getattr(method, "required", []) or []:
        if args.get(param) in (None, "", [], {}):
            missing.append(param)
    args = {k: v for k, v in args.items()
            if k in (getattr(method, "properties", {}) or {})}
    info = {"selector": True, "method": method.name,
            "plan": not missing, "missing": missing}
    if missing:
        return None, info
    from bfcl_mt_agent import Call
    return [Call(method.name, args)], info


def plan_turn(agent, query: str):
    """Return Calls for a high-confidence schema match, else None."""
    return plan_turn_info(agent, query)[0]
