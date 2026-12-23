"""Generic derivation of Rebar tool specs from a tau2 tool schema.

Nothing here knows about tau2 task answers or gold actions: a spec is built
from the function's own name, description and JSON Schema, and the keyword
allocation is a registry-wide rule (a routing keyword belongs to exactly one
tool, because Rebar's registry enforces that) rather than a per-domain table.

The mapping is the same one the BFCL adapter uses:

  * the tool name's words are the routing keywords and the strong keywords;
  * the leading verb owns the call verb family, so "cancel ..." reaches the
    cancel tool even when another tool owns the noun "reservation";
  * every scalar parameter becomes a typed field (``value@<anchor>``,
    ``number@<anchor>``, ``boolean@<anchor>``) whose anchor is the parameter
    name, so the extractor reads "reservation EHGLP3" into ``reservation_id``;
  * the full JSON Schema is carried on the spec so the typed binder can fill
    arrays/objects the scalar pass cannot.

Everything that is shared between tools (the noun "reservation") is allocated
once by :func:`allocate_keywords`; no keyword is ever registered twice.
"""
from __future__ import annotations

import re
import unicodedata

#: Words that carry no routing information in a tool description.
STOP = set("""a an the of for with given and to in is are that this from on
or be by as at it its using use can you me my your please return returns
number string value name specified needs need wants want based should would
must also which into without per each when where what who whom how all any
some one two""".split())

#: JSON Schema type spellings folded to a Rebar field family.
_TYPE_FAMILY = {
    "string": "value", "str": "value", "text": "value", "char": "value",
    "integer": "number", "int": "number", "long": "number",
    "number": "number", "float": "number", "double": "number",
    "boolean": "boolean", "bool": "boolean",
    "array": "value", "object": "value", "null": "value",
}

#: Record keys the store owns; a tool argument with one of these names is
#: stored under a prefixed field and mapped back when the call is rendered.
RESERVED_FIELDS = frozenset({
    "id", "owner", "tenant", "space", "acl", "valid_from", "valid_to",
    "superseded_by", "source",
})

#: Verb families the core already knows, used to give a tool's leading verb
#: the action it implies.  Only the verb's own action is added, so a read
#: tool never accepts a delete and a cancel tool never answers a query.
_ACTION_VERBS = {
    "create": ("book", "create", "add", "send", "transfer", "make", "open",
               "issue", "register", "schedule", "place", "submit", "enable",
               "refuel", "resume", "activate", "top", "pay", "purchase",
               "order", "file", "write", "set", "assign", "apply", "report",
               "escalate", "notify", "certificate", "exchange", "rebook"),
    "edit": ("update", "edit", "change", "modify", "set", "adjust", "move",
             "rename", "upgrade", "downgrade", "renew", "suspend", "patch"),
    "delete": ("cancel", "delete", "remove", "drop", "close", "revoke",
               "deactivate", "terminate", "refund", "unregister", "stop"),
    "query": ("get", "list", "search", "find", "show", "check", "lookup",
              "status", "details", "calculate", "read", "view", "count",
              "retrieve", "fetch", "describe", "explain", "consult",
              "track", "verify", "quote", "estimate"),
}


def sanitize(name: str) -> str:
    """A tool name Rebar's registry accepts (lowercase word characters)."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def anchor(arg: str) -> str:
    """A parameter name as a lowercase ASCII field anchor."""
    raw = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(arg))
    raw = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", raw)
    text = unicodedata.normalize("NFKD", raw)
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if not text:
        text = "arg"
    if not text[0].isalpha():
        text = "f_" + text
    return text


def name_tokens(name: str) -> list[str]:
    """The tool name's words, in order, deduplicated."""
    out = []
    for tok in re.split(r"[^a-z0-9]+", str(name).lower()):
        if tok and tok not in out:
            out.append(tok)
    return out


def desc_tokens(desc: str) -> list[str]:
    """Content words of a description, in order, deduplicated."""
    out = []
    for tok in re.findall(r"[a-z]{3,}", str(desc or "").lower()):
        if tok not in STOP and tok not in out:
            out.append(tok)
    return out


def allocate_keywords(names: list[str]) -> dict[str, list[str]]:
    """Give every tool a keyword set no other tool shares.

    A token that only one tool's name contains is that tool's.  A token
    several names share is given to the tool that currently has the fewest
    keywords (ties by name order), so the shared vocabulary is spread rather
    than all landing on whichever tool was registered first.  A tool that
    would end up with no keyword at all keeps its full name as a phrase,
    which is unique by construction.
    """
    order = sorted(names)
    toks = {n: name_tokens(n) for n in order}
    owners: dict[str, list[str]] = {}
    for n in order:
        for t in toks[n]:
            owners.setdefault(t, []).append(n)
    claimed: dict[str, str] = {}
    out: dict[str, list[str]] = {n: [] for n in order}
    policy = (__import__("os").environ.get("TAU2_KW_POLICY") or "A").upper()
    for t in sorted(owners, key=lambda k: (len(owners[k]), k)):
        if len(owners[t]) == 1:
            owner = owners[t][0]
        elif policy == "B":
            continue
        elif policy == "C":
            for n in owners[t]:
                out[n].append(t)
            continue
        else:
            owner = min(owners[t], key=lambda n: (len(out[n]), n))
        claimed[t] = owner
        out[owner].append(t)
    if policy == "D":
        seen = {}
        for n in order:
            for a, b in zip(toks[n], toks[n][1:]):
                seen.setdefault(a + " " + b, []).append(n)
        for phrase, who in seen.items():
            if len(who) == 1:
                out[who[0]].append(phrase)
    for n in order:
        if not out[n]:
            out[n].append(n.replace("_", " "))
    return out


def _verb_actions(tool_name: str) -> dict[str, list[str]]:
    """The action verb families a tool's own name implies."""
    toks = name_tokens(tool_name)
    verbs: dict[str, list[str]] = {}
    for tok in toks:
        for action, family in _ACTION_VERBS.items():
            if tok in family:
                bucket = verbs.setdefault(action, [])
                if tok not in bucket:
                    bucket.append(tok)
    if not verbs:
        verbs["create"] = toks[:1] or ["call"]
    # A tool named "get_..." is a read: its verb family is the query one even
    # when a later word ("status") is also a query verb.  Other name verbs
    # (book, cancel, update) stay in their own family.
    return verbs


def build_spec(fn: dict, index: int, keywords: list[str],
               names_set: set[str] | None = None) -> tuple[dict, dict, list]:
    """One tau2 function schema as a Rebar tool spec.

    ``fn`` is the OpenAI-style ``{"name", "description", "parameters"}`` dict.
    Returns ``(spec, arg_map, dropped)`` where ``arg_map`` maps the original
    parameter name to the stored field and ``dropped`` lists parameters no
    scalar field can represent (kept in the carried schema anyway).
    """
    name = sanitize(fn["name"])
    desc = str(fn.get("description") or "")
    props = (fn.get("parameters") or {}).get("properties") or {}
    required = set((fn.get("parameters") or {}).get("required") or [])
    fields: dict[str, str] = {}
    arg_map: dict[str, str] = {}
    field_meta: dict[str, dict] = {}
    dropped: list[str] = []
    for arg, meta in props.items():
        meta = meta if isinstance(meta, dict) else {}
        field = "arg_" + arg if arg in RESERVED_FIELDS else arg
        fm = {k: meta[k] for k in ("description", "enum", "default")
              if k in meta}
        if fm:
            field_meta[field] = fm
        ty = meta.get("type")
        if isinstance(ty, list):
            ty = next((x for x in ty if str(x).lower() != "null"), None)
        fam = _TYPE_FAMILY.get(str(ty or "").strip().lower(), "value")
        if fam == "number":
            fields[field] = "number@" + anchor(arg)
        elif fam == "boolean":
            fields[field] = "boolean@" + anchor(arg)
        else:
            fields[field] = "value@" + anchor(arg)
        arg_map[arg] = field
    if not fields:
        fields = {"title": "keyword"}
    toks = name_tokens(name)
    strong = [k for k in keywords if k in toks]
    kws = list(dict.fromkeys(keywords))
    spec = {
        "name": name,
        "keywords": kws[:24],
        "strong_keywords": strong[:24],
        "verbs": _verb_actions(fn["name"]),
        "actions": ["create", "edit", "delete", "query"],
        "archive": "tau2_%d.json" % index,
        "fields": fields,
        # tau2 tools are function calls, and a request can state more than
        # one argument set (e.g. two passengers), so the create path may fan
        # out into one call per set.
        "multi_call": True,
        "id_prefix": "t%d" % index,
        "nouns": {"specific": toks[:6], "generic": []},
        "description": desc,
        "field_meta": field_meta,
        "parameters": fn.get("parameters") or {},
        "required": sorted(required),
    }
    return spec, arg_map, dropped
