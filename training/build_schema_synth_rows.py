"""Synthesize varied, state-bearing rows from public tool schema docs.

The generator reads only function schema JSONL documents (name, description,
input parameters, response schema).  It creates query/arguments from those
documents and, for state episodes, a synthetic prior tool result and a
dialogue state in the format consumed by ``build_mt_pointer_dataset.py``.
No benchmark episodes, questions, or gold calls are read.

Kinds of generated rows:
* single-call: one offered function with 12 description/value variants;
* multi-turn: a prior tool call/result in state, then a target call whose
  required arguments are copied from that state when possible;
* multi-call: two or three calls in one compound request;
* no-call, clarify, and missing-function rows for mode coverage.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable


def load_docs(docs_dir: str) -> dict[str, list[dict]]:
    """Load schema documents grouped by their JSONL file stem."""
    out: dict[str, list[dict]] = {}
    for path in sorted(Path(docs_dir).glob("*.json")):
        rows = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("name"):
                rows.append(row)
        if rows:
            out[path.stem] = rows
    return out


def strip_boilerplate(description: str) -> str:
    text = str(description or "").strip()
    marker = "Tool description:"
    if marker in text:
        text = text.split(marker, 1)[1].strip()
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        text = "perform the requested operation"
    return text[0].lower() + text[1:] if text[0].isupper() else text


def _enum_values(description: str) -> list[Any]:
    match = re.search(r"\[Enum\]:\s*(\[[^\]]*\])", str(description or ""))
    if not match:
        return []
    try:
        values = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return []
    return list(values) if isinstance(values, (list, tuple)) else []


def _example_value(description: str) -> str | None:
    text = str(description or "")
    for pattern in (
            r"such as ['\"]([^'\"]+)['\"]",
            r"e\.g\.,?\s*['\"]([^'\"]+)['\"]",
            r"example[: ]+['\"]([^'\"]+)['\"]"):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _keyed_value(key: str, variant: int) -> str:
    low = str(key or "").lower()
    if "email" in low:
        return "user%d@example.com" % (variant % 20)
    if "phone" in low:
        return "555-01%02d" % (variant % 100)
    if "city" in low:
        return ["Paris", "Rome", "Tokyo", "Lima", "Cairo", "Sydney",
                "Madrid", "Toronto"][variant % 8]
    if "date" in low:
        return "2024-05-%02d" % (1 + variant % 28)
    if "time" in low:
        return "%02d:%02d" % (8 + variant % 12, 10 * (variant % 6))
    if "symbol" in low or "ticker" in low:
        return ["AAPL", "GOOG", "MSFT", "TSLA", "AMZN", "META"][variant % 6]
    if "file" in low or "path" in low:
        return ["notes.txt", "report.txt", "demo.md", "data.csv",
                "plan.json"][variant % 5]
    if "id" in low:
        return "ID%05d" % (1000 + variant)
    if "name" in low:
        return ["Alice", "Bob", "Carol", "David", "Eve",
                "Frank"][variant % 6]
    return ["value", "alpha", "test", "sample", "item", "demo",
            "draft", "primary", "beta", "final"][variant % 10]


def _value(prop: dict, variant: int, key: str = "") -> Any:
    if "default" in prop and variant == 0:
        return prop["default"]
    enum = _enum_values(prop.get("description", ""))
    if enum:
        return enum[variant % len(enum)]
    typ = prop.get("type", "string")
    if typ == "boolean":
        return bool(variant % 2)
    if typ in ("integer", "int", "number", "float", "double"):
        values = [10, 20, 1, 2, 50, 100, 5, 15]
        if typ in ("number", "float", "double"):
            values = [float(x) for x in values]
        return values[variant % len(values)]
    if typ in ("array", "list"):
        items = prop.get("items") or {}
        return [_value(items, variant, key)] if isinstance(items, dict) else []
    if typ in ("object", "dict"):
        sub = prop.get("properties") or {}
        if isinstance(sub, dict) and sub:
            return {k: _value(v, variant, k) for k, v in sub.items()}
        return {}
    example = _example_value(prop.get("description", ""))
    if example:
        return example
    return _keyed_value(key, variant)


def _args(schema: dict, variant: int) -> dict[str, Any]:
    params = schema.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    required = list(params.get("required") or [])
    chosen = required[:]
    optional = [name for name in props if name not in required]
    if variant % 3 == 1 and optional:
        chosen += optional[:2]
    args = {}
    for name in chosen:
        prop = props.get(name) or {}
        args[name] = _value(prop if isinstance(prop, dict) else {}, variant, name)
    return args


def _arg_phrase(args: dict, variant: int) -> str:
    if not args:
        return ""
    items = sorted(args.items())
    joined = ", ".join("%s=%r" % (key, value) for key, value in items)
    if variant % 4 == 0:
        return " Use " + joined + "."
    if variant % 4 == 1:
        return " Set " + ", ".join(
            "%s to %r" % (key, value) for key, value in items) + "."
    if variant % 4 == 2:
        return " with " + joined + "."
    return " The " + " and ".join(
        "%s is %r" % (key, value) for key, value in items) + "."


_QUERY_TEMPLATES = [
    "Please {desc}",
    "Could you {desc}?",
    "I need help: {desc}",
    "Do this for me: {desc}",
    "I would like to {desc}",
    "Can you please {desc} now?",
    "Help me {desc}",
    "Please go ahead and {desc}",
    "Could you handle this: {desc}",
    "Would you {desc}?",
    "Let's {desc}",
    "Action needed: {desc}",
]


def _query(schema: dict, args: dict, variant: int) -> str:
    desc = strip_boilerplate(schema.get("description", ""))
    text = _QUERY_TEMPLATES[variant % len(_QUERY_TEMPLATES)].format(desc=desc)
    text += _arg_phrase(args, variant)
    return text


def _query_without_args(schema: dict, variant: int) -> str:
    desc = strip_boilerplate(schema.get("description", ""))
    return _QUERY_TEMPLATES[variant % len(_QUERY_TEMPLATES)].format(desc=desc)


def _response_value(spec: dict, variant: int = 0) -> Any:
    if not isinstance(spec, dict):
        return None
    props = spec.get("properties")
    if isinstance(props, dict) and props:
        out = {}
        for key, prop in props.items():
            if str(key).startswith("_"):
                continue
            out[key] = _schema_value(prop, variant, key)
        return out
    return _schema_value(spec, variant, "")


def _schema_value(spec: dict, variant: int, key: str) -> Any:
    if not isinstance(spec, dict):
        return None
    if isinstance(spec.get("properties"), dict):
        return _response_value(spec, variant)
    typ = spec.get("type")
    if typ in ("array", "list"):
        items = spec.get("items") or {"type": "string"}
        return [_schema_value(items, variant, key)]
    if typ == "boolean":
        return bool(variant % 2)
    if typ in ("integer", "int", "number", "float", "double"):
        return _value(spec, variant, key)
    if typ in ("object", "dict"):
        return {}
    return _value(spec, variant, key)


def _walk_scalars(obj: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).startswith("_"):
                continue
            yield from _walk_scalars(
                value, "%s.%s" % (prefix, key) if prefix else str(key))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj[:6]):
            yield from _walk_scalars(value, "%s[%d]" % (prefix, i))
    elif isinstance(obj, (str, int, float, bool)) and obj is not None:
        yield prefix, obj


def _state_values(prior_result: Any, prior_args: dict) -> dict:
    values = {}
    for key, value in _walk_scalars(prior_result):
        tail = key.rsplit(".", 1)[-1]
        if tail:
            values.setdefault(tail, value)
    for key, value in _walk_scalars(prior_args):
        tail = key.rsplit(".", 1)[-1]
        if tail:
            values.setdefault(tail, value)
    return values


def _state(prior_schema: dict, prior_args: dict, prior_result: Any,
           turn: int = 2) -> dict:
    name = str(prior_schema.get("name") or "tool")
    entities = []
    seq = 0
    for key, value in _walk_scalars(prior_result):
        tail = key.rsplit(".", 1)[-1]
        if not tail:
            continue
        seq += 1
        entities.append({
            "kind": tail, "value": value, "producer": name, "turn": 1,
            "seq": seq, "source": "result", "field": key,
        })
    for key, value in _walk_scalars(prior_args):
        tail = key.rsplit(".", 1)[-1]
        if not tail:
            continue
        seq += 1
        entities.append({
            "kind": tail, "value": value, "producer": name, "turn": 1,
            "seq": seq, "source": "arg", "field": key,
        })
    return {
        "turn": int(turn),
        "entities": entities,
        "pending": [],
        "last_method": name,
        "last_args": dict(prior_args or {}),
        "recent_results": [prior_result],
        "tool_history": [{"name": name, "args": dict(prior_args or {}),
                          "result": prior_result, "turn": 1}],
        "tool_errors": [],
        "user_facts": {},
        "_seq": seq,
    }


def _base_row(query: str, catalogue: list[dict], calls: list[dict],
              state: dict, mode: str, mode_target: int, source: str) -> dict:
    return {
        "query": query,
        "functions": catalogue,
        "calls": calls,
        "mode": mode,
        "mode_target": mode_target,
        "state": state,
        "source": source,
    }


def make_single_rows(docs: dict[str, list[dict]], variants: int = 12) -> list[dict]:
    rows = []
    for domain, catalogue in docs.items():
        for schema in catalogue:
            name = str(schema.get("name"))
            for variant in range(variants):
                args = _args(schema, variant)
                rows.append(_base_row(
                    _query(schema, args, variant), catalogue,
                    [{"name": name, "args": args}], {}, "call", 0,
                    "synthetic-schema-open:%s:single" % domain))
    return rows


def make_multi_turn_rows(docs: dict[str, list[dict]],
                         variants: int = 16) -> list[dict]:
    rows = []
    for domain, catalogue in docs.items():
        for prior_index, prior in enumerate(catalogue):
            prior_args = _args(prior, prior_index)
            prior_result = _response_value(prior.get("response") or {},
                                           prior_index)
            if prior_result is None:
                prior_result = {}
            values = _state_values(prior_result, prior_args)
            other = [fn for fn in catalogue
                     if str(fn.get("name")) != str(prior.get("name"))]
            if not other:
                continue
            state = _state(prior, prior_args, prior_result)
            for variant in range(variants):
                target = other[(prior_index + variant * 3) % len(other)]
                target_args = _args(target, variant + prior_index)
                state_params = []
                for key in list(target_args):
                    if key in values:
                        target_args[key] = values[key]
                        state_params.append(key)
                target_desc = strip_boilerplate(
                    target.get("description", ""))
                text = _QUERY_TEMPLATES[
                    (variant + prior_index) % len(_QUERY_TEMPLATES)
                ].format(desc=target_desc)
                if state_params:
                    text += " Use the " + ", ".join(
                        "%s from the previous result" % key
                        for key in state_params) + "."
                literals = {key: value for key, value in target_args.items()
                            if key not in state_params}
                text += _arg_phrase(literals, variant)
                rows.append(_base_row(
                    text, catalogue,
                    [{"name": str(target.get("name")), "args": target_args}],
                    state, "call", 0,
                    "synthetic-schema-open:%s:multiturn" % domain))
    return rows


def make_multi_call_rows(docs: dict[str, list[dict]],
                         variants: int = 8) -> list[dict]:
    rows = []
    for domain, catalogue in docs.items():
        for variant in range(variants):
            if len(catalogue) < 2:
                continue
            count = 2 if variant % 3 else min(3, len(catalogue))
            chosen = [catalogue[(variant * 5 + i * 3) % len(catalogue)]
                      for i in range(count)]
            calls = []
            parts = []
            for i, schema in enumerate(chosen):
                args = _args(schema, variant + i)
                calls.append({"name": str(schema.get("name")), "args": args})
                parts.append(_QUERY_TEMPLATES[
                    (variant + i) % len(_QUERY_TEMPLATES)
                ].format(desc=strip_boilerplate(
                    schema.get("description", ""))) + _arg_phrase(args, variant + i))
            query = "Please do the following: " + " Also, ".join(parts)
            rows.append(_base_row(
                query, catalogue, calls, {}, "call", 0,
                "synthetic-schema-open:%s:multicall" % domain))
    return rows


def make_mode_rows(docs: dict[str, list[dict]], seed: int = 0) -> list[dict]:
    rows = []
    no_call_queries = [
        "Thanks, that's all.", "No further action needed.",
        "Perfect, nothing else for now.", "That answers my question.",
        "Please stop here.", "We're done for today.",
    ]
    for domain, catalogue in docs.items():
        for index, schema in enumerate(catalogue):
            # no-call rows keep the catalogue offered but ask for no tool.
            for j in range(2):
                rows.append(_base_row(
                    no_call_queries[(index + j + seed) % len(no_call_queries)],
                    catalogue, [], {}, "no_call", 2,
                    "synthetic-schema-open:%s:nocall" % domain))
            required = list((schema.get("parameters") or {}).get(
                "required") or [])
            if required:
                rows.append(_base_row(
                    _query_without_args(schema, index + seed),
                    catalogue, [], {}, "clarify", 1,
                    "synthetic-schema-open:%s:clarify" % domain))
            # missing-function: remove the requested method from the offered
            # catalogue, keeping siblings as distractors.
            reduced = [fn for fn in catalogue
                       if str(fn.get("name")) != str(schema.get("name"))]
            if reduced:
                rows.append(_base_row(
                    _query_without_args(schema, index + seed + 1),
                    reduced, [], {}, "need_method", 3,
                    "synthetic-schema-open:%s:missing" % domain))
    return rows


def make_rows(docs: dict[str, list[dict]], variants: int = 12,
              multi_variants: int = 16, multicall_variants: int = 8,
              seed: int = 0) -> list[dict]:
    rows = make_single_rows(docs, variants=variants)
    rows += make_multi_turn_rows(docs, variants=multi_variants)
    rows += make_multi_call_rows(docs, variants=multicall_variants)
    rows += make_mode_rows(docs, seed=seed)
    return rows


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domains", nargs="*", default=None,
                    help="Optional schema file stems (e.g. vehicle_control).")
    ap.add_argument("--variants", type=int, default=12,
                    help="Single-call variants per function.")
    ap.add_argument("--multi-variants", type=int, default=16,
                    help="Multi-turn variants per prior function.")
    ap.add_argument("--multicall-variants", type=int, default=8,
                    help="Compound-call rows per domain.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(list(argv) if argv is not None else None)

    docs = load_docs(args.docs_dir)
    if args.domains:
        wanted = set(args.domains)
        docs = {key: value for key, value in docs.items() if key in wanted}
    rows = make_rows(
        docs, variants=max(1, args.variants),
        multi_variants=max(0, args.multi_variants),
        multicall_variants=max(0, args.multicall_variants),
        seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "domains": sorted(docs),
                      "tools": sum(len(v) for v in docs.values()),
                      "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
