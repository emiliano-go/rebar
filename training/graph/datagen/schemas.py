"""Tool schemas with varied names, argument names and parameter descriptions.

Each tool has a Role, kept out of the prompt: the operation (get, list, count, search, compute),
its domain, and the actual argument name for each canonical role (key, enum, limit, query, a,
b, percent, amount). Naming pools:
- std: standard names, used by train, heldout_world, heldout_paraphrase and heldout_entity.
- alt: disjoint names, used by heldout_schema (unseen schemas).
Compute tools use std names in heldout_family, which the training splits never contain.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from training.graph.datagen.worlds import DOMAINS

VARIANTS = 3
OPS = ("get", "list", "count", "search")
COMPUTE_FNS = ("add", "subtract", "multiply", "percent_of")

_STD_NOUN = {"contact": "contact", "order": "order", "ticket": "ticket", "invoice": "invoice",
             "inventory": "inventory_item", "event": "calendar_event", "file": "file",
             "thread": "message_thread"}
_ALT_NOUN = {"contact": "customer_record", "order": "purchase", "ticket": "support_case",
             "invoice": "bill", "inventory": "stock_sku", "event": "meeting_slot",
             "file": "document", "thread": "conversation"}
_STD_KEY = {"contact": "contact_id", "order": "order_id", "ticket": "ticket_id",
            "invoice": "invoice_id", "inventory": "sku", "event": "event_id", "file": "file_id",
            "thread": "thread_id"}
_ALT_KEY = {"contact": "cust_ref", "order": "purchase_no", "ticket": "case_no",
            "invoice": "bill_code", "inventory": "item_code", "event": "slot_id",
            "file": "doc_handle", "thread": "convo_key"}
_STD_ENUM = {"contact": "tier", "order": "status", "ticket": "status", "invoice": "status",
             "inventory": "warehouse", "event": "day", "file": "folder", "thread": "channel"}
_ALT_ENUM = {"contact": "level", "order": "state", "ticket": "stage", "invoice": "payment_state",
             "inventory": "site", "event": "weekday", "file": "category", "thread": "medium"}
_VERBS = {
    "std": {"get": ("get", "fetch", "lookup"), "list": ("list", "enumerate", "browse"),
            "count": ("count", "tally", "total"), "search": ("search", "find", "query")},
    "alt": {"get": ("retrieve", "read_one", "open_record"),
            "list": ("catalog", "index", "page_through"),
            "count": ("how_many", "sum_up", "cardinality"), "search": ("match", "seek", "discover")},
}
_NAME_FORMS = ("{verb}_{noun}", "{noun}_{verb}", "{verb}_{noun}")
_COMPUTE_NAMES = {
    "std": {"add": ("add_numbers", "sum_two", "plus"),
            "subtract": ("subtract_numbers", "difference", "minus"),
            "multiply": ("multiply_numbers", "product_of", "times"),
            "percent_of": ("percent_of", "pct_of_amount", "percentage_of")},
    "alt": {"add": ("total_pair", "add_pair", "sum_values"),
            "subtract": ("gap_between", "subtract_pair", "delta"),
            "multiply": ("multiply_pair", "scale_by", "mult_values"),
            "percent_of": ("share_of", "portion_of_total", "rate_of")},
}
_COMPUTE_ARGS = {"std": {"a": "a", "b": "b", "percent": "percent", "amount": "amount"},
                 "alt": {"a": "x", "b": "y", "percent": "rate", "amount": "base"}}


@dataclass(frozen=True)
class Role:
    op: str                      # get | list | count | search | compute
    domain: str | None           # None for compute
    fn: str | None               # compute function
    args: tuple[tuple[str, str], ...]   # canonical role -> actual argument name
    naming: str                  # std | alt
    variant: int

    def arg(self, canonical: str) -> str:
        return dict(self.args)[canonical]

    @property
    def key(self) -> str:
        return f"{self.naming}/{self.op}/{self.domain or self.fn}/{self.variant}"


def _desc_key(noun: str, example: str, v: int) -> str:
    return [f"The {noun} identifier, for example {example}.",
            f"Unique reference of the {noun} to read ({example}).",
            f"Which {noun} to fetch, by its id such as {example}."][v]


def _desc_enum(plural: str, enum: str, v: int) -> str:
    return [f"Only {plural} whose {enum} matches this value.",
            f"{enum} filter applied to {plural}.",
            f"Restrict results to {plural} with this {enum}."][v]


def _desc_limit(v: int) -> str:
    return ["Maximum number of results to return.", "How many items to return at most.",
            "Cap on the number of matches."][v]


def _desc_query(noun: str, v: int) -> str:
    return [f"Text to match against the {noun} name or title.",
            f"Free-text fragment to search for in each {noun}.",
            f"Words to look for in the {noun} record."][v]


def _example_id(domain: str) -> str:
    return f"{DOMAINS[domain].prefix}-1234"


def _tool(name: str, role: Role, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"name": name, "access": "read",
            "parameters": {"type": "object", "properties": props, "required": required}}


def domain_tool(domain: str, op: str, naming: str, variant: int) -> tuple[dict[str, Any], Role]:
    """One tool for (domain, op) under a naming pool and variant index."""
    dom = DOMAINS[domain]
    noun = (_STD_NOUN if naming == "std" else _ALT_NOUN)[domain]
    key = (_STD_KEY if naming == "std" else _ALT_KEY)[domain]
    enum = (_STD_ENUM if naming == "std" else _ALT_ENUM)[domain]
    verb = _VERBS[naming][op][variant]
    form = _NAME_FORMS[variant]
    plural_noun = noun + "s"
    name = form.format(verb=verb, noun=noun if op in ("get", "search") else plural_noun)
    if naming == "std" and op == "get":
        name = f"{verb}_{noun}"
    args: dict[str, str] = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    if op == "get":
        args["key"] = key
        props[key] = {"type": "string",
                      "description": _desc_key(noun, _example_id(domain), variant)}
        required = [key]
    elif op in ("list", "count"):
        args["enum"] = enum
        enum_prop = {"type": "string", "enum": list(dom.values),
                     "description": _desc_enum(plural_noun, enum, variant)}
        if op == "list":
            args["limit"] = "limit" if variant == 0 else ("max_results" if variant == 1 else "top_n")
            props = {enum: enum_prop,
                     args["limit"]: {"type": "integer",
                                     "description": _desc_limit(variant)}}
            required = [enum]
        else:
            props = {enum: enum_prop}
            required = [enum]
    elif op == "search":
        args["query"] = "query" if variant == 0 else ("text" if variant == 1 else "term")
        args["limit"] = "limit" if variant == 0 else ("max_results" if variant == 1 else "top_n")
        props = {args["query"]: {"type": "string",
                                 "description": _desc_query(noun, variant)},
                 args["limit"]: {"type": "integer", "description": _desc_limit(variant)}}
        required = [args["query"]]
    role = Role(op=op, domain=domain, fn=None,
                args=tuple(sorted(args.items())), naming=naming, variant=variant)
    return _tool(name, role, props, required), role


def compute_tool(fn: str, naming: str, variant: int) -> tuple[dict[str, Any], Role]:
    """Arithmetic tools for the held-out family."""
    name = _COMPUTE_NAMES[naming][fn][variant]
    names = _COMPUTE_ARGS[naming]
    if fn == "percent_of":
        props = {names["percent"]: {"type": "number",
                                    "description": "Percentage value, for example 25 for 25%."},
                 names["amount"]: {"type": "number", "description": "Base amount."}}
        req = [names["percent"], names["amount"]]
        args = (("amount", names["amount"]), ("percent", names["percent"]))
    else:
        props = {names["a"]: {"type": "number", "description": "First operand."},
                 names["b"]: {"type": "number", "description": "Second operand."}}
        req = [names["a"], names["b"]]
        args = (("a", names["a"]), ("b", names["b"]))
    role = Role(op="compute", domain=None, fn=fn, args=args, naming=naming, variant=variant)
    return _tool(name, role, props, req), role


def pool(naming: str, domains: tuple[str, ...], compute: bool) -> list[tuple[dict[str, Any], Role]]:
    """Every tool of a naming pool for the given domains (and compute tools, if asked)."""
    out: list[tuple[dict[str, Any], Role]] = []
    for variant in range(VARIANTS):
        for domain in domains:
            for op in OPS:
                out.append(domain_tool(domain, op, naming, variant))
        if compute:
            for fn in COMPUTE_FNS:
                out.append(compute_tool(fn, naming, variant))
    names = [t["name"] for t, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate tool names in pool {naming} {domains}: {names}")
    return out


def offered(rng: random.Random, needed: list[tuple[dict[str, Any], Role]],
            candidates: list[tuple[dict[str, Any], Role]]
            ) -> list[tuple[dict[str, Any], Role]]:
    """The needed tools plus up to two distractors (any of the candidates), shuffled."""
    names = {t["name"] for t, _ in needed}
    extras = [c for c in candidates if c[0]["name"] not in names]
    rng.shuffle(extras)
    chosen = list(needed) + extras[: rng.randint(0, 2)]
    rng.shuffle(chosen)
    return chosen


def describe_arg(text: str) -> str:
    """Descriptions are part of the prompt through the property schema; keep them ASCII."""
    return text.encode("ascii", "replace").decode("ascii")
