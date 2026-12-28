#!/usr/bin/env python3
"""Build schema-conditioned actionability data from open datasets only.

Sources:
- open function-calling rows (Glaive/Hermes local JSONL exports)
- open conversation data already built for the conversation head
  (MASSIVE/MRDA/MultiWOZ); only non-action social/statement/preference rows
  are used as no-call examples.

No BFCL episode file, BFCL question, or BFCL gold call is read.

The synthetic counterfactual labels are what teach capability:
- same request + full offered schema -> call/satisfiable
- remove the required method -> clarify/missing_method
- method description request with a required parameter omitted ->
  clarify/missing_param
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from training.open_tool_docs import OUT as OPEN_DOCS, refuse_benchmark  # noqa: E402

NO_ACTION_COARSE = {"social", "preference", "statement"}


def _parse_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            out = ast.literal_eval(value)
            return out if isinstance(out, list) else []
        except Exception:
            return []
    if isinstance(value, dict):
        return [value]
    return []


def _spec(fn):
    if not isinstance(fn, dict):
        return None
    fn = fn.get("function") if isinstance(fn.get("function"), dict) else fn
    name = str(fn.get("name") or "").strip()
    if not name:
        return None
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    return {
        "name": name,
        "description": str(fn.get("description") or "").strip(),
        "parameters": params,
        "required": list(params.get("required") or []),
        "props": props,
    }


def _gold_names(row):
    names = set()
    for c in _parse_list(row.get("calls")):
        if isinstance(c, dict):
            n = c.get("name") or c.get("function") or c.get("tool")
            if n:
                names.add(str(n))
    if row.get("target"):
        names.add(str(row["target"]))
    return names


def _load_open_rows(path, cap=None):
    from training.eval_guard import refuse_benchmark

    path = refuse_benchmark(path)
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            query = str(row.get("query") or "").strip()
            specs = [_spec(x) for x in _parse_list(row.get("functions") or row.get("tools") or [])]
            specs = [s for s in specs if s]
            gold = _gold_names(row)
            if not query or len(specs) < 2 or not (gold & {s["name"] for s in specs}):
                continue
            rows.append((query, specs, gold))
            if cap is not None and len(rows) >= cap:
                break
    return rows


def _family(name):
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", str(name).lower()) if t]
    return toks[0] if toks else str(name).lower()


def _compact(spec):
    desc = str(spec.get("description") or "")
    if "tool description:" in desc.lower():
        cut = desc.lower().index("tool description:") + len("tool description:")
        desc = desc[cut:].strip()
    return {
        "name": spec["name"],
        "description": desc[:260],
        "required": list(spec.get("required") or []),
        "props": {k: str((v or {}).get("type", "any"))
                  for k, v in (spec.get("props") or {}).items()},
    }


def _schema_query(spec):
    desc = spec.get("description") or ""
    if "tool description:" in desc.lower():
        cut = desc.lower().index("tool description:") + len("tool description:")
        desc = desc[cut:].strip()
    if not desc:
        desc = spec["name"].replace("_", " ").replace("-", " ")
    return desc[:300]


def _load_schema_docs(doc_dir):
    from training.eval_guard import refuse_benchmark

    doc_dir = refuse_benchmark(doc_dir)
    specs = []
    if not os.path.isdir(doc_dir):
        return specs
    for path in sorted(glob.glob(os.path.join(doc_dir, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                except Exception:
                    continue
                sp = _spec(doc)
                if sp:
                    sp["api"] = os.path.splitext(os.path.basename(path))[0]
                    specs.append(sp)
    return specs


def _sample_value(pname, meta):
    meta = meta or {}
    typ = str(meta.get("type") or "string")
    enum = meta.get("enum")
    if enum:
        return str(enum[0])
    low = str(pname).lower()
    if typ in ("integer", "number", "float"):
        return "3"
    if typ == "boolean":
        return "true"
    if "email" in low:
        return "alex@example.com"
    if "url" in low or "link" in low:
        return "https://example.com"
    if "path" in low or "file" in low:
        return "report.txt"
    if "date" in low or "time" in low:
        return "2024-05-01"
    if "city" in low:
        return "San Francisco"
    if "phone" in low:
        return "555-0100"
    if "id" in low:
        return "ID123"
    return "sample_value"


def _schema_doc_queries(spec, rng):
    desc = _schema_query(spec).lower().rstrip(".")
    req = list(spec.get("required") or [])
    props = spec.get("props") or {}
    templates = [
        "Could you %s?",
        "I need help to %s.",
        "Please %s.",
        "Can you help me %s?",
        "I'd like you to %s.",
        "Would you mind helping me %s?",
    ]
    values = [(p, _sample_value(p, props.get(p))) for p in req]
    rows = []
    for tmpl in templates:
        body = tmpl % desc
        if values:
            # vary the value phrasing so the head learns the slot, not a
            # single template
            parts = []
            for k, v in values:
                style = rng.choice([
                    "%s is %s" % (k.replace("_", " "), v),
                    "%s=%s" % (k, v),
                    "with %s %s" % (k.replace("_", " "), v),
                    "for %s" % (v,),
                    "%s %r" % (k.replace("_", " "), v),
                    "using %r" % (v,),
                ])
                parts.append(style)
            pose = rng.choice([
                " " + " and ".join(parts) + ".",
                " Use " + ", ".join(parts) + ".",
                " (" + ", ".join(parts) + ").",
                " The details are " + ", ".join(parts) + ".",
            ])
            body = body + pose
        if tmpl in ("Can you help me %s?", "I'd like you to %s."):
            body = rng.choice([
                "I've been working on this for a while. " + body,
                "After reviewing everything, " + body,
                "Here's what I need: " + body,
                body,
            ])
        rows.append(body)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-jsonl", action="append", default=[])
    ap.add_argument("--conversation", default="/data/agent-work/tmp/conversation_head_train.jsonl")
    ap.add_argument("--out", default="/data/agent-work/tmp/actionability_train.jsonl")
    ap.add_argument("--eval-out", default="/data/agent-work/tmp/actionability_eval.jsonl")
    ap.add_argument("--meta-out", default="/data/agent-work/tmp/actionability_meta.json")
    ap.add_argument("--max-open", type=int, default=12000)
    ap.add_argument("--max-no-action", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-family-frac", type=float, default=0.15)
    ap.add_argument("--schema-doc-dir", default=OPEN_DOCS, type=refuse_benchmark)
    ap.add_argument("--max-schema-doc-rows", type=int, default=6000)
    args = ap.parse_args()

    if not args.open_jsonl:
        args.open_jsonl = ["/data/agent-work/tmp/glaive_fc_12k.jsonl",
                           "/data/agent-work/tmp/hermes_fc_10k.jsonl"]
    rng = random.Random(args.seed)
    open_rows = []
    for path in args.open_jsonl:
        open_rows.extend(_load_open_rows(path, cap=args.max_open // max(1, len(args.open_jsonl))))
    rng.shuffle(open_rows)

    # Hold out whole name-family groups so the head is evaluated on tool names
    # it has not seen as gold methods.
    all_specs = {s["name"]: s for _q, specs, _g in open_rows for s in specs}
    families = sorted({_family(n) for n in all_specs})
    rng.shuffle(families)
    n_eval = max(1, int(len(families) * args.eval_family_frac))
    eval_fams = set(families[:n_eval])

    rows = []
    for query, specs, gold in open_rows:
        # Keep the query short enough for the hashed encoder; original open
        # rows are already single requests.
        query = re.sub(r"\s+", " ", query).strip()
        full = [_compact(s) for s in specs]
        if len(full) > 8:
            # deterministic subset that always retains a gold method
            keep = [s for s in full if s["name"] in gold]
            rest = [s for s in full if s["name"] not in gold]
            rng.shuffle(rest)
            full = (keep + rest)[:8]
            rng.shuffle(full)
        row_family = sorted({_family(n) for n in gold})
        split = "eval" if any(f in eval_fams for f in row_family) else "train"
        if split == "train":
            # Do not expose a held-out method name as a candidate during train.
            full = [s for s in full if _family(s["name"]) not in eval_fams]
            if not full:
                continue
        rows.append({"query": query, "tools": full, "action": "call",
                     "capability": "satisfiable", "split": split,
                     "family": row_family, "source": "open_fc",
                     "gold": sorted(gold)})
        # Missing-method counterfactual: remove every gold method.
        missing_tools = [s for s in full if s["name"] not in gold]
        if missing_tools:
            rows.append({"query": query, "tools": missing_tools,
                         "action": "clarify", "capability": "missing_method",
                         "split": split, "family": row_family,
                         "source": "open_fc_counterfactual_missing_method",
                         "gold": sorted(gold)})

    # Synthetic call/missing rows from public tool schema documents only
    # (method metadata, never benchmark episode text).  These teach the head
    # that required parameter values being present/absent changes capability.
    schema_docs = _load_schema_docs(args.schema_doc_dir)
    for spec in schema_docs:
        fam = _family(spec["name"])
        split = "eval" if fam in eval_fams else "train"
        # Candidate pool excludes held-out families for training rows.
        pool = [x for x in schema_docs
                if _family(x["name"]) != fam
                and (split == "eval" or _family(x["name"]) not in eval_fams)]
        rng.shuffle(pool)
        # Same-API alternatives are the hard negatives: a request can name
        # an operation whose sibling tools are offered, but the operation
        # itself is still absent.  This teaches capability, not domain.
        same = [x for x in schema_docs
                if x.get("api") == spec.get("api")
                and x["name"] != spec["name"]
                and (split == "eval" or _family(x["name"]) not in eval_fams)]
        rng.shuffle(same)
        # BFCL-style catalogues can offer a whole API (30+ sibling tools).
        # Include the full same-API set so the head learns capability in the
        # presence of many plausible-but-wrong siblings, not just 3 of them.
        others = ([_compact(x) for x in same[:30]]
                  + [_compact(x) for x in pool[:2]])
        for q in _schema_doc_queries(spec, rng):
            rows.append({"query": q, "tools": [_compact(spec)] + others,
                         "action": "call", "capability": "satisfiable",
                         "split": split, "family": [fam],
                         "source": "open_schema_doc_synthetic_call",
                         "gold": [spec["name"]]})
            req = list(spec.get("required") or [])
            if req:
                # Remove one required value from the synthetic query while
                # keeping the method schema offered.
                drop = rng.choice(req)
                qmiss = q
                # Build a cleaner missing-value query: description + all but
                # one required value.
                body = q
                # remove a sample value token if present
                vals = [_sample_value(k, (spec.get("props") or {}).get(k))
                        for k in req]
                for k, v in zip(req, vals):
                    if k == drop:
                        body = re.sub(r"(?i)" + re.escape(k.replace("_", " ")) +
                                      r"(?:\s*(?:is|=|with)\s*)" + re.escape(str(v)),
                                      "", body)
                        body = re.sub(r"(?i)" + re.escape(k) +
                                      r"(?:\s*(?:is|=|with)\s*)" + re.escape(str(v)),
                                      "", body)
                        body = re.sub(r"(?i)with\s+" + re.escape(k.replace("_", " ")) +
                                      r"\s+" + re.escape(str(v)), "", body)
                body = re.sub(r"\s+", " ", body).replace(" ,", ",").replace("( )", "")
                rows.append({"query": body, "tools": [_compact(spec)] + others,
                             "action": "clarify", "capability": "missing_param",
                             "split": split, "family": [fam],
                             "source": "open_schema_doc_missing_param",
                             "gold": [spec["name"]]})
                miss_tools = others
                rows.append({"query": qmiss, "tools": miss_tools,
                             "action": "clarify", "capability": "missing_method",
                             "split": split, "family": [fam],
                             "source": "open_schema_doc_missing_method",
                             "gold": [spec["name"]]})
    # Cap the synthetic schema-doc rows deterministically.
    syn = [r for r in rows if str(r.get("source", "")).startswith("open_schema_doc_")]
    if len(syn) > args.max_schema_doc_rows:
        keep_ids = set(rng.sample(range(len(syn)), args.max_schema_doc_rows))
        rows = [r for r in rows if not str(r.get("source", "")).startswith("open_schema_doc_")] + [
            r for i, r in enumerate(syn) if i in keep_ids]

    # Missing-parameter examples from open tool descriptions: the request
    # names the capability, but a required value is not supplied.
    schema_rows = []
    for name, spec in all_specs.items():
        fam = _family(name)
        if fam in eval_fams:
            split = "eval"
        else:
            split = "train"
        req = list(spec.get("required") or [])
        if not req:
            continue
        q = _schema_query(spec)
        if not q:
            continue
        # Keep schema on the row so the head sees offered tool metadata.
        schema_rows.append({"query": q, "tools": [_compact(spec)],
                            "action": "clarify",
                            "capability": "missing_param", "split": split,
                            "family": [fam], "source": "open_schema_missing_param",
                            "gold": [name]})
    rng.shuffle(schema_rows)
    rows.extend(schema_rows[:max(2000, len(open_rows) // 3)])

    # Non-action turns from open conversation data. Only social, preference,
    # and statement rows are used; open "request" rows are not forced into
    # no-call.
    conv_rows = []
    args.conversation = refuse_benchmark(args.conversation)
    if os.path.exists(args.conversation):
        with open(args.conversation, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                coarse = str(r.get("coarse") or "")
                text = re.sub(r"\s+", " ", str(r.get("text") or "")).strip()
                if coarse not in NO_ACTION_COARSE or len(text) < 2:
                    continue
                conv_rows.append((text, coarse))
    rng.shuffle(conv_rows)
    conv_rows = conv_rows[:args.max_no_action]
    pool = list(all_specs.values())
    for text, coarse in conv_rows:
        tools = [_compact(s) for s in rng.sample(pool, min(4, len(pool)))]
        rows.append({"query": text, "tools": tools, "action": "no_call",
                     "capability": "satisfiable",
                     "split": "train" if rng.random() > 0.15 else "eval",
                     "family": [], "source": "open_conversation_" + coarse,
                     "gold": []})

    rng.shuffle(rows)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    for split, path in (("train", args.out), ("eval", args.eval_out)):
        with open(path, "w", encoding="utf-8") as fh:
            for r in by_split[split]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter((r["split"], r["action"], r["capability"]) for r in rows)
    meta = {
        "train": len(by_split["train"]), "eval": len(by_split["eval"]),
        "eval_families": sorted(eval_fams),
        "counts": {"|".join(k): v for k, v in counts.items()},
        "sources": [os.path.basename(p) for p in args.open_jsonl] +
                   ([os.path.basename(args.conversation)]
                    if os.path.exists(args.conversation) else []) +
                   (["public_tool_schema_docs"]
                    if any(str(r.get("source", "")).startswith("open_schema_doc_")
                           for r in rows) else []),
        "no_bfcl_episodes": True,
        "no_bfcl_gold": True,
    }
    with open(args.meta_out, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
