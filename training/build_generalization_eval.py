"""Build a frozen, eval-only held-out generalization suite.

Rows come from schema docs for the held-out domains in
``mt_generalization_split.json``.  The suite has two kinds:

* ``eval_id_chain``: prior tool result carries a scalar that a later target
  tool requires; the target query uses only a terse template and the chained
  value is absent from the query text.
* ``eval_terse_single``: the same target tools in a single-turn terse control
  with no state, so template transfer can be separated from state chaining.

No training rows are emitted.  No BFCL episodes/questions/gold calls are read.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from training.build_mt_pointer_dataset import enrich_row
from training.build_schema_synth_rows import (
    _arg_phrase, _args, _response_value, _state, _walk_scalars,
    load_docs, strip_boilerplate,
)
from training.audit_generalization_suite import audit_suite_rows
from training.generalization_split import audit_rows, load_manifest

_ID_RE = re.compile(r"\b(?:id|identifier|uuid|reference|token|key|code)\b", re.I)
_ENTITY_STOP = {
    "id", "identifier", "the", "of", "to", "for", "on", "in", "a", "an",
    "is", "are", "this", "that", "returned", "retrieved", "posted", "new",
    "newly", "placed", "cancelled", "cancel", "get", "retrieve", "comment",
    "comments", "where", "users", "mentioned", "use", "using", "current",
    "set", "value", "optional", "required", "retrieve", "data", "info",
    "information", "details", "detail", "result", "response", "specified",
    "given", "provided", "the", "and", "or", "from", "by", "with", "as",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _props(spec: Any) -> dict:
    if not isinstance(spec, dict):
        return {}
    params = spec.get("parameters")
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        return params["properties"]
    return {}


def _flat(spec: Any, prefix: str = "") -> Iterable[tuple[str, dict]]:
    if not isinstance(spec, dict):
        return
    props = spec.get("properties")
    if isinstance(props, dict) and props:
        for key, prop in props.items():
            if str(key).startswith("_"):
                continue
            yield from _flat(prop, "%s.%s" % (prefix, key) if prefix else str(key))
        return
    yield prefix, spec


def _type_name(spec: dict) -> str:
    typ = str((spec or {}).get("type") or "string").lower()
    if typ in ("str", "text"):
        return "string"
    if typ in ("int", "integer"):
        return "integer"
    if typ in ("float", "double", "number"):
        return "number"
    if typ in ("bool", "boolean"):
        return "boolean"
    return typ


def _types_compatible(a: str, b: str) -> bool:
    if a == b:
        return True
    return {a, b} == {"integer", "number"}


def _has_id_semantics(text: str, name: str = "") -> bool:
    return bool(_ID_RE.search(str(text or ""))) or str(name).lower().endswith("id")


def _desc_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9_]+", str(text or "").lower()))
    return {token for token in tokens
            if len(token) >= 3 and token not in _ENTITY_STOP}


def _alias_key(pair: dict) -> tuple:
    return (pair.get("prior"), pair.get("target"), pair.get("response_path"),
            pair.get("param"))


def _pairs(prior: dict, target: dict) -> list[dict]:
    """Candidate chains where prior response values feed target required args."""
    tprops = _props(target)
    required = list((target.get("parameters") or {}).get("required") or [])
    response = prior.get("response") or {}
    out = []
    for path, rprop in _flat(response):
        tail = path.rsplit(".", 1)[-1]
        if not tail:
            continue
        for param in required:
            pprop = tprops.get(param) or {}
            if _norm(tail) != _norm(param):
                # Entity-gated aliases: generic `id` may feed `<entity>_id`
                # only when both descriptions name the same entity; suffix
                # aliases require shared description tokens too.
                theirs = _desc_tokens(pprop.get("description", ""))
                ours = _desc_tokens(rprop.get("description", ""))
                shared = theirs & ours
                if not shared:
                    continue
                tail_l = tail.lower()
                param_l = param.lower()
                rule = ""
                if tail_l == "id" and param_l.endswith("_id"):
                    rule = "id_to_entity_id"
                elif (tail_l.endswith(param_l) or param_l.endswith(tail_l)):
                    rule = "suffix_prefix"
                if not rule:
                    continue
                name_match = False
                match_kind = "alias:%s" % rule
                alias_rule = rule
            else:
                name_match = True
                match_kind = "exact"
                alias_rule = ""
                shared = _desc_tokens(pprop.get("description", "")) & \
                    _desc_tokens(rprop.get("description", ""))
            type_match = _types_compatible(
                _type_name(rprop), _type_name(pprop))
            id_sem = (_has_id_semantics(rprop.get("description", ""), tail)
                      or _has_id_semantics(
                          pprop.get("description", ""), param))
            if not (name_match and type_match):
                if not (match_kind.startswith("alias:") and type_match):
                    continue
            if id_sem:
                value_kind = "id"
            elif _type_name(pprop) in ("integer", "number"):
                value_kind = "quantity"
            else:
                value_kind = "string"
            out.append({
                "prior": str(prior.get("name")),
                "target": str(target.get("name")),
                "response_path": path,
                "param": param,
                "match_kind": match_kind,
                "alias_rule": alias_rule,
                "value_kind": value_kind,
                "signals": {"name": name_match, "type": type_match,
                            "id": id_sem,
                            "shared_entity_tokens": sorted(shared)},
                "prior_schema": prior,
                "target_schema": target,
            })
    return out


def _chain_value(prior_result: Any, path: str, expected_type: str) -> Any:
    for key, value in _walk_scalars(prior_result):
        if key == path or key.endswith("." + path):
            if _value_type_ok(value, expected_type):
                return value
    return None


def _value_type_ok(value: Any, typ: str) -> bool:
    if typ in ("string", "str", "text"):
        return isinstance(value, str)
    if typ in ("integer", "int"):
        return isinstance(value, int) and not isinstance(value, bool)
    if typ in ("number", "float", "double"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if typ in ("boolean", "bool"):
        return isinstance(value, bool)
    return value is not None


def _state_two(a_schema: dict, a_args: dict, a_result: Any,
               b_schema: dict, b_args: dict, b_result: Any) -> dict:
    state = _state(a_schema, a_args, a_result, turn=3)
    b_entities = []
    seq = len(state.get("entities") or [])
    for key, value in _walk_scalars(b_result):
        tail = key.rsplit(".", 1)[-1]
        if not tail:
            continue
        seq += 1
        b_entities.append({
            "kind": tail, "value": value,
            "producer": str(b_schema.get("name")), "turn": 2,
            "seq": seq, "source": "result", "field": key})
    state["entities"] = list(state.get("entities") or []) + b_entities
    state["last_method"] = str(b_schema.get("name"))
    state["last_args"] = dict(b_args or {})
    state["recent_results"] = [a_result, b_result]
    state["tool_history"] = list(state.get("tool_history") or []) + [{
        "name": str(b_schema.get("name")), "args": dict(b_args or {}),
        "result": b_result, "turn": 2}]
    state["_seq"] = seq
    return state


def _terse_query(desc: str, literals: dict, templates: list[str],
                 variant: int) -> str:
    template = templates[variant % len(templates)]
    return template.format(desc=desc) + _arg_phrase(literals, variant)


def _row(domain: str, catalogue: list[dict], query: str, calls: list[dict],
         state: dict, kind: str, pattern: str, templates: list[str],
         variant: int, value_kind: str = "", match_kind: str = "",
         alias_rule: str = "", chained_param: str = "",
         chained_value: Any = None, state_depth: int = 0) -> dict:
    return {
        "query": query,
        "functions": catalogue,
        "calls": calls,
        "mode": "call",
        "mode_target": 0,
        "state": state,
        "domain": domain,
        "template_family": "terse",
        "template": templates[variant % len(templates)],
        "state_pattern": pattern,
        "value_kind": value_kind or "none",
        "match_kind": match_kind or "control",
        "alias_rule": alias_rule,
        "chained_param": chained_param,
        "chained_value": chained_value,
        "state_depth": state_depth,
        "kind": kind,
        "evaluation_only": True,
        "source": "generalization-eval:%s:%s" % (domain, kind),
    }


def make_eval_rows(docs: dict[str, list[dict]], manifest: dict) -> tuple[list[dict], dict]:
    held = set((manifest.get("schema_docs") or {}).get("held_out_domains") or [])
    templates = list(
        ((manifest.get("query_templates") or {}).get("families") or {}
         ).get("terse") or [])
    if not templates:
        raise RuntimeError("terse template family is empty")
    rows: list[dict] = []
    seen: set[tuple] = set()
    pair_stats = {}
    target_for_controls = set()
    aliases = set(_alias_key(entry)
                  for entry in (manifest.get("eval_aliases") or []))

    for domain in sorted(held):
        catalogue = docs.get(domain)
        if not catalogue:
            continue
        domain_pairs = []
        for a_index, prior in enumerate(catalogue):
            for b_index, target in enumerate(catalogue):
                if a_index == b_index:
                    continue
                for pair in _pairs(prior, target):
                    if pair["match_kind"] != "exact" and \
                            _alias_key(pair) not in aliases:
                        continue
                    pair["a_index"] = a_index
                    pair["b_index"] = b_index
                    domain_pairs.append(pair)
        pair_stats[domain] = {
            "candidate_pairs": len(domain_pairs),
            "id_pairs": sum(1 for p in domain_pairs if p["signals"]["id"]),
            "alias_pairs": sum(1 for p in domain_pairs
                               if p["match_kind"] != "exact"),
            "value_kinds": {
                kind: sum(1 for p in domain_pairs
                          if p["value_kind"] == kind)
                for kind in ("id", "quantity", "string")},
            "pairs": [{
                "prior": p["prior"], "target": p["target"],
                "response_path": p["response_path"], "param": p["param"],
                "match_kind": p["match_kind"],
                "alias_rule": p["alias_rule"],
                "value_kind": p["value_kind"],
                "signals": p["signals"],
            } for p in domain_pairs],
        }
        for pair_index, pair in enumerate(domain_pairs):
            prior = pair["prior_schema"]
            target = pair["target_schema"]
            target_for_controls.add((domain, str(target.get("name"))))
            for spec_index, (depth, style_offset) in enumerate(
                    ((1, 0), (1, 1), (2, 0), (2, 2))):
                prior_args = _args(prior, pair_index + depth)
                prior_result = _response_value(
                    prior.get("response") or {}, pair_index + depth)
                if not isinstance(prior_result, dict):
                    prior_result = {}
                pprop = (_props(target).get(pair["param"]) or {})
                typ = _type_name(pprop)
                value = _chain_value(prior_result, pair["response_path"], typ)
                if value is None:
                    continue
                style = (pair_index + style_offset) % len(templates)
                variant = pair_index + spec_index + depth * 3
                target_args = _args(target, variant + pair_index)
                target_args[pair["param"]] = value
                literals = {k: v for k, v in target_args.items()
                            if k != pair["param"]}
                desc = strip_boilerplate(target.get("description", ""))
                query = _terse_query(desc, literals, templates, variant)
                if str(value) in query:
                    continue
                if str(target.get("name")).lower() in query.lower():
                    continue
                if depth == 1:
                    state = _state(prior, prior_args, prior_result, turn=2)
                else:
                    others = [fn for fn in catalogue
                              if str(fn.get("name")) not in (
                                  pair["prior"], pair["target"])]
                    if not others:
                        continue
                    b_schema = others[(pair_index + style) % len(others)]
                    b_args = _args(b_schema, variant + 7)
                    b_result = _response_value(
                        b_schema.get("response") or {}, variant + 7)
                    if b_result is None:
                        b_result = {}
                    state = _state_two(
                        prior, prior_args, prior_result,
                        b_schema, b_args, b_result)
                row = _row(
                    domain, catalogue, query,
                    [{"name": str(target.get("name")),
                      "args": target_args}],
                    state, "eval_result_chain", "result_chain", templates,
                    variant, value_kind=pair["value_kind"],
                    match_kind=pair["match_kind"],
                    alias_rule=pair["alias_rule"],
                    chained_param=pair["param"],
                    chained_value=value,
                    state_depth=depth)
                # The chained value must actually be present in the typed
                # ledger after enrichment; otherwise the row is not a valid
                # result-chain test.
                enriched = enrich_row(row, max_values=16)
                if not any(span.get("value") == value
                           for span in enriched.get("ledger_spans") or []):
                    continue
                key = (domain, pair["prior"], pair["target"],
                       pair["param"], query, depth)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
            # End depth/pair generation.

    # Single-turn controls: same held-out domains and target tools, no state.
    for domain, catalogue in docs.items():
        if domain not in held:
            continue
        by_name = {str(fn.get("name")): fn for fn in catalogue}
        for name in sorted(n for d, n in target_for_controls if d == domain):
            target = by_name.get(name)
            if target is None:
                continue
            for style in range(len(templates)):
                args = _args(target, style + len(name))
                desc = strip_boilerplate(target.get("description", ""))
                query = _terse_query(desc, args, templates, style)
                row = _row(
                    domain, catalogue, query,
                    [{"name": name, "args": args}], {},
                    "eval_terse_single", "none", templates, style)
                key = (domain, "single", name, style)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)

    return rows, pair_stats


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-dir", required=True)
    ap.add_argument("--manifest", default="training/mt_generalization_split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    args = ap.parse_args(list(argv) if argv is not None else None)

    manifest = load_manifest(args.manifest)
    docs = load_docs(args.docs_dir)
    rows, pair_stats = make_eval_rows(docs, manifest)
    audit = audit_rows(rows, manifest, "eval")
    schema_audit = audit_suite_rows(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "rows": len(rows),
        "by_kind": {kind: sum(1 for r in rows if r.get("kind") == kind)
                    for kind in ("eval_result_chain", "eval_terse_single")},
        "by_value_kind": {
            kind: sum(1 for r in rows if r.get("value_kind") == kind
                      and r.get("kind") == "eval_result_chain")
            for kind in ("id", "quantity", "string")},
        "by_domain": {domain: sum(1 for r in rows if r.get("domain") == domain)
                      for domain in sorted({str(r.get("domain")) for r in rows})},
        "pair_stats": pair_stats,
        "audit": audit,
        "schema_audit": schema_audit,
        "out": str(out),
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if not audit.get("ok") or not schema_audit.get("ok") else 0


if __name__ == "__main__":
    raise SystemExit(main())
