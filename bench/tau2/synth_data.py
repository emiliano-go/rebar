"""tau2-shaped training rows for the FunctionPlanner head.

The planner learns to select a method and point at its arguments.  Its own
training data is Savant/open-schema function-calling rows, which look
nothing like a customer-service call: the methods are tau2 tools and the
values are reservation codes, user handles, order numbers, emails and
dates.

This module writes rows in the planner's own format

    {"query": ..., "functions": [<OpenAI function dict>...],
     "calls": [{"<tool name>": {<arg>: <value>}}]}

from the *tool schemas only*: the tau2 environment's tools are turned into
catalogues, and a user turn is generated from a template with values that
the sentence states literally (so the span targets are well defined).  It
reads no tau2 task, no gold action and no evaluation criterion.

Usage:
    python bench/tau2/synth_data.py --domain airline --count 400 \
        --out /data/agent-work/tmp/tau2_synth/airline.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

#: How each parameter family is written by a person and what literal it
#: takes.  Keyed by the parameter's last word, so a schema's own names
#: decide (reservation_id, user_id, order_id, ...).
_ID_SHAPES = {
    "reservation": "%s%s%d",       # EHGLP3 style
    "user": "%s_%s_%d",              # emma_kim_9957
    "order": "#W%d",
    "item": "%d",
    "product": "%d",
    "payment": "credit_card_%d",
    "flight": "%s%d",
    "certificate": "cert_%d",
    "bill": "B%d",
    "line": "L%d",
    "plan": "P%d",
    "customer": "%s_%s_%d",
    "incident": "INC%d",
    "ticket": "TCK%d",
    "device": "DEV%d",
}
_FIRST = ["Emma", "Raj", "Noah", "Yusuf", "Aarav", "Sofia", "Liam", "Mia"]
_LAST = ["Kim", "Sanchez", "Muller", "Rossi", "Garcia", "Patel", "Chen"]
_CITIES = ["New York", "Los Angeles", "San Francisco", "Chicago", "Boston",
           "Seattle", "Austin", "Denver"]
_AIRPORTS = ["JFK", "LAX", "SFO", "ORD", "BOS", "SEA", "AUS", "DEN"]


def _cap(words: str) -> str:
    return " ".join(w.capitalize() for w in re.split(r"[_\s]+", words) if w)


def _value(arg: str, meta: dict, rng: random.Random, tool: str):
    """A synthetic literal for one parameter, shaped like the parameter."""
    meta = meta or {}
    enum = meta.get("enum")
    if enum:
        return rng.choice(list(enum))
    ty = meta.get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if str(x).lower() != "null"), None)
    ty = str(ty or "string").lower()
    low = arg.lower()
    if ty in ("integer", "number"):
        return rng.randint(1, 40)
    if ty == "boolean":
        return rng.choice([True, False])
    if ty == "array":
        items = meta.get("items") if isinstance(meta.get("items"), dict) else {}
        return [_value(arg, items, rng, tool) for _ in range(rng.randint(1, 2))]
    if ty == "object":
        return {"k": rng.randint(1, 9)}
    if "email" in low:
        return "%s.%s%d@example.com" % (rng.choice(_FIRST).lower(),
                                       rng.choice(_LAST).lower(),
                                       rng.randint(10, 99))
    if "date" in low:
        return "2024-%02d-%02d" % (rng.randint(1, 12), rng.randint(1, 28))
    if "zip" in low or "postal" in low:
        return "%05d" % rng.randint(10000, 99999)
    if "phone" in low:
        return "%03d-%03d-%04d" % (rng.randint(200, 999), rng.randint(200, 999),
                                  rng.randint(0, 9999))
    if low.endswith("first_name"):
        return rng.choice(_FIRST)
    if low.endswith("last_name"):
        return rng.choice(_LAST)
    if "airport" in low or low in ("origin", "destination"):
        return rng.choice(_AIRPORTS)
    if "city" in low:
        return rng.choice(_CITIES)
    if "cabin" in low:
        return rng.choice(["basic_economy", "economy", "business"])
    if low.endswith(("_id", "_ids")) or low == "id":
        entity = next((w for w in low.split("_") if w in _ID_SHAPES), "")
        first, last = rng.choice(_FIRST), rng.choice(_LAST)
        if entity in ("user", "customer"):
            return "%s_%s_%d" % (first.lower(), last.lower(),
                                rng.randint(1000, 9999))
        if entity == "order":
            return "#W%d" % rng.randint(1000000, 9999999)
        if entity == "payment":
            return "credit_card_%d" % rng.randint(1000, 9999)
        if entity == "reservation":
            return "%s%d" % ("".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ")
                                    for _ in range(5)), rng.randint(1, 9))
        if entity == "flight":
            return "%s%d" % (rng.choice(["AA", "UA", "DL"]), rng.randint(10, 999))
        if entity:
            return "%s%d" % (entity[:3].upper(), rng.randint(100, 9999))
        return "ID%d" % rng.randint(1000, 9999)
    return "%s %d" % (_cap(arg), rng.randint(1, 9))


def _verb(tool: str) -> str:
    toks = [t for t in tool.split("_") if t]
    return toks[0] if toks else "call"


def _object(tool: str) -> str:
    toks = [t for t in tool.split("_") if t]
    return " ".join(toks[1:]) if len(toks) > 1 else "request"


#: Sentence frames.  Each states every value literally, so the planner's
#: span targets are exactly the words the person said.
_FRAMES = (
    "I need to {verb} the {object} {first}",
    "Can you {verb} {object} {first} for me?",
    "Please {verb} {first}.",
    "My {first_arg} is {first}, could you {verb} it?",
    "I want to {verb} the {object} with {first_arg} {first}",
    "{verb} the {object} {first} and tell me what happens",
    "Could you {verb} the {object}? The {first_arg} is {first}.",
)


def generate_row(fns: list[dict], rng: random.Random, max_tools: int = 8) -> dict | None:
    """One synthetic (catalogue, query, call) row from schemas only."""
    if not fns:
        return None
    catalogue = rng.sample(fns, min(len(fns), rng.randint(2, max_tools)))
    target = rng.choice(catalogue)
    props = ((target.get("parameters") or {}).get("properties") or {})
    required = list((target.get("parameters") or {}).get("required") or [])
    args = {}
    for arg in required or list(props)[:2]:
        if arg in props:
            args[arg] = _value(arg, props[arg], rng, target["name"])
    if not args:
        return None
    first_arg, first = next(iter(args.items()))
    frame = rng.choice(_FRAMES)
    query = frame.format(verb=_verb(target["name"]),
                         object=_object(target["name"]).replace("_", " "),
                         first_arg=first_arg.replace("_", " "),
                         first=first if isinstance(first, str) else str(first))
    return {"query": query, "functions": catalogue,
            "calls": [{target["name"]: args}]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ.setdefault("TAU2_DATA_DIR", "/data/tau2-bench/data")
    if "/data/tau2-bench/src" not in sys.path:
        sys.path.insert(0, "/data/tau2-bench/src")
    import importlib

    mod = importlib.import_module("tau2.domains.%s.environment" % args.domain)
    env = mod.get_environment()
    fns = []
    for tool in env.get_tools():
        sch = tool.openai_schema
        sch = sch() if callable(sch) else sch
        fns.append(sch["function"])
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    written = 0
    with open(args.out, "w") as fh:
        while written < args.count:
            row = generate_row(fns, rng, max_tools=args.max_tools)
            if row is None:
                continue
            fh.write(json.dumps(row) + "\n")
            written += 1
    print("wrote %d rows for %s to %s" % (written, args.domain, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
