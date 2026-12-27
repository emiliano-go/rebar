"""Generic call ordering and schema-type/unit formatting for MT.

No benchmark labels: ordering follows explicit Ref dependencies plus auth/cd
preconditions, and formatting follows the method's schema type/description.
Set REBAR_MT_ORDER_FORMAT=0 to disable for an ablation.
"""
from __future__ import annotations

import os
import re


def enabled() -> bool:
    return str(os.environ.get("REBAR_MT_ORDER_FORMAT", "1")).strip().lower() not in (
        "0", "false", "off", "no")


def _refs(call):
    out = []
    for value in (getattr(call, "args", {}) or {}).values():
        idx = getattr(value, "index", None)
        if isinstance(idx, int):
            out.append(idx)
    return out


def _topological(calls):
    n = len(calls)
    deps = {i: set() for i in range(n)}
    for j, call in enumerate(calls):
        for i in _refs(call):
            if 0 <= i < j:
                deps[j].add(i)
    out, done = [], set()
    while len(out) < n:
        ready = [i for i in range(n) if i not in done and deps[i] <= done]
        if not ready:
            return list(calls)
        i = ready[0]
        out.append(calls[i]); done.add(i)
    return out


def order_calls(agent, calls):
    calls = list(calls or ())
    if len(calls) <= 1:
        return calls
    calls = _topological(calls)
    # Preserve the original order for independent calls: filesystem/state
    # operations can be order-sensitive even without an explicit Ref.  Only
    # topological Ref dependencies justify a move.
    return calls


def _to_number(value, kind):
    if isinstance(value, (int, float)):
        return value
    if not isinstance(value, str):
        return value
    s = value.strip().replace(",", "")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*$", s)
    if not m:
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)\b", s)
    if not m:
        return value
    num = float(m.group(1))
    if kind in ("integer", "int"):
        return int(num)
    if kind in ("number", "float"):
        return num
    return value


def _convert_units(value, desc, kind):
    if not isinstance(value, str):
        return value
    low = value.lower()
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(km|kilometers?|miles?|mi)\b", low)
    if m:
        num = float(m.group(1)); unit = m.group(2)
        if ("mile" in desc.lower() or "miles" in desc.lower()) and unit in ("km", "kilometer", "kilometers"):
            return num * 0.621371
        if ("km" in desc.lower() or "kilometer" in desc.lower()) and unit in ("mi", "mile", "miles"):
            return num / 0.621371
        return num
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(c|f|celsius|fahrenheit)\b", low)
    if m:
        num = float(m.group(1)); unit = m.group(2)
        if "celsius" in desc.lower() and unit == "f":
            return (num - 32.0) * 5.0 / 9.0
        if "fahrenheit" in desc.lower() and unit == "c":
            return num * 9.0 / 5.0 + 32.0
        return num
    return value


def coerce_call(agent, call):
    method = agent.method(getattr(call, "name", ""))
    if method is None:
        return call
    for param, value in list((getattr(call, "args", {}) or {}).items()):
        if value is None or hasattr(value, "index"):
            continue
        kind = str(method.param_type(param) or "any").lower()
        desc = str(method.param_desc(param) or "").lower()
        if kind in ("boolean", "bool") and isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "yes", "1", "on"):
                call.args[param] = True
            elif low in ("false", "no", "0", "off"):
                call.args[param] = False
            continue
        if "celsius" in desc or "fahrenheit" in desc:
            v = _convert_units(value, desc, kind)
            if isinstance(v, float):
                call.args[param] = v
            continue
        if kind in ("integer", "int", "number", "float"):
            if isinstance(value, str) and re.search(r"km|mile|celsius|fahrenheit", value, re.I):
                v = _convert_units(value, desc, kind)
                if isinstance(v, float):
                    call.args[param] = v
                    continue
            call.args[param] = _to_number(value, kind)
        elif isinstance(value, str) and re.search(r"\d", value):
            # schema says string, but a numeric field description may still
            # require numeric formatting; keep string unless explicitly typed
            continue
    return call


def order_and_format(agent, calls):
    if not enabled():
        return list(calls or ())
    ordered = order_calls(agent, calls)
    return [coerce_call(agent, c) for c in ordered]
