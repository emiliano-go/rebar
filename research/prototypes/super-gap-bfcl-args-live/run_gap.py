#!/usr/bin/env python3
"""Paired BFCL v3 gap experiments on the real Rebar harness (CPU only).

Runs one official category through ``tool_system/bfcl_official.run_single_turn``
with a switchable stack of research layers, so every arm is scored by the
official ``bfcl_eval`` 2025.6.11 checker on the same rows.

Layers
  coerce   coerce each bound argument to the JSON type the schema declares
           (typed repair before the checker sees the call)
  prune    bound the offered candidate set to the schema shortlist before
           inference (retrieval-bounded registry)
  propose  pool calls from several decompositions of the turn and certify a
           multiset (all-or-one per argument, distinct calls, required complete)
  transport  rebuild the call multiset from segment proposals using
           k = max distinct values per argument and positional pairing

Usage (from this worktree):
  PYTHONPATH=$PWD:$PWD/tool_system:$PWD/core_py:$PWD/model \
  REBAR_FASTPATH_LIB=... BFCL_OFFICIAL_DATA=... \
  python research/prototypes/super-gap-bfcl-args-live/run_gap.py \
      --category parallel --layers coerce --out arm.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

import bfcl_official as bo  # noqa: E402


# -- layer 1: typed coercion --------------------------------------------------
def coerce_value(value, declared):
    t = str(declared or "any").lower()
    try:
        if t == "string":
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, (int, float)):
                return ("%d" % value) if float(value).is_integer() else str(value)
            if isinstance(value, list):
                return ", ".join(str(v) for v in value)
            return value if isinstance(value, str) else str(value)
        if t in ("integer", "int", "long", "short", "byte"):
            if isinstance(value, bool):
                return int(value)
            if isinstance(value, str):
                return int(float(value.strip()))
            return int(value)
        if t in ("number", "float", "double"):
            return float(value)
        if t in ("boolean", "bool"):
            if isinstance(value, str):
                return value.strip().lower() in ("true", "1", "yes")
            return bool(value)
        if t in ("array", "list", "tuple", "arraylist"):
            return value if isinstance(value, list) else [value]
    except (TypeError, ValueError):
        return value
    return value


def make_coerced_render(original):
    def render_call(original_name, args, spec, language):
        props = (spec.get("parameters") or {}).get("properties") or {}
        coerced = {}
        for arg, value in args.items():
            coerced[arg] = coerce_value(value, (props.get(arg) or {}).get("type"))
        return original(original_name, coerced, spec, language)
    return render_call


# -- layer 2: retrieval-bounded candidate set --------------------------------
_STOP = set("the a an of for with and to in is are that this from on or be by "
            "as at it using can you me my your please get find calculate "
            "compute return number string value name specified needs need "
            "wants want based should would must also which into without per "
            "each when where what".split())


def _toks(s):
    return {t for t in re.findall(r"[a-z0-9]+", str(s).lower())
            if len(t) > 2} - _STOP


def tool_score(text, fn):
    """Name-weighted lexical evidence for one offered function."""
    tt = _toks(text)
    name = _toks(fn.get("name"))
    desc = _toks(fn.get("description"))
    params = set()
    for p, v in ((fn.get("parameters") or {}).get("properties") or {}).items():
        params |= _toks(p) | _toks((v or {}).get("description"))
    return 3 * len(tt & name) + len(tt & params) + 0.5 * len(tt & desc)


def make_pruned_specs(original, instances, k):
    """Offer only the rule's top-k functions for each instance.

    ``run_single_turn`` walks ``instances`` in order and calls
    ``_instance_specs(inst["function"])`` once per instance, so the matching
    question text is recovered from the walk itself.
    """
    queue = iter(instances)

    def instance_specs(functions):
        try:
            inst = next(queue)
        except StopIteration:
            inst = None
        specs = original(functions)
        if inst is None or len(specs) <= k:
            return specs
        text = bo.user_text(inst)
        ranked = sorted(specs, key=lambda n: -tool_score(
            text, next(f for f in functions if f.get("name") == n)))
        keep = ranked[:k]
        return {n: specs[n] for n in keep}
    return instance_specs


# -- layer 2c: compiled schema fallback ---------------------------------------
def _prop_type(prop):
    return str(prop.get("type") or "string").lower()


def _num_list(text):
    """The longest comma/space separated run of numbers (a data list)."""
    best = []
    for m in re.finditer(r"-?\d+(?:\.\d+)?(?:\s*[,;]\s*-?\d+(?:\.\d+)?)+", text):
        vals = [float(x) if "." in x else int(x)
                for x in re.findall(r"-?\d+(?:\.\d+)?", m.group())]
        if len(vals) > len(best):
            best = vals
    return best


def _unit_number(text, prop):
    desc = str(prop.get("description") or "").lower()
    nums = [(m.start(), float(m.group()) if "." in m.group() else int(m.group()))
            for m in re.finditer(r"-?\d+(?:\.\d+)?", text)]
    if not nums:
        return None
    unit = re.search(r"(?:in|of)\s+([a-z% ]{2,20})", desc)
    if unit:
        words = [w for w in unit.group(1).split() if len(w) > 2]
        for pos, v in nums:
            after = text[pos:pos + 30].lower()
            if any(w in after for w in words):
                return v
    return nums[0][1]


def schema_extract(prop, text, arg=""):
    """A typed mention for one property, compiled from its JSON schema."""
    t = _prop_type(prop)
    enum = prop.get("enum")
    if enum:
        low = text.lower()
        for e in enum:
            if str(e).lower() in low:
                return e
    if t in ("array", "list"):
        items = prop.get("items") or {}
        it = _prop_type(items)
        if it in ("number", "integer", "float", "int"):
            nums = _num_list(text)
            if nums:
                return [int(v) if it in ("integer", "int") and float(v).is_integer() else v
                        for v in nums]
        m = re.search(r"\[([^\]]+)\]", text)
        if m:
            return [x.strip() for x in m.group(1).split(",") if x.strip()]
        return None
    if t in ("number", "integer", "float", "int"):
        v = _unit_number(text, prop)
        if v is None:
            return None
        return int(v) if t in ("integer", "int") and float(v).is_integer() else v
    if t == "boolean":
        return True if re.search(r"\b(true|yes|include|enable)\b", text, re.I) else None
    if t == "object":
        sub = {}
        for k, sp in (prop.get("properties") or {}).items():
            v = schema_extract(sp, text, k)
            if v is not None:
                sub[k] = v
        return sub or None
    q = re.search(r"'([^']+)'|\"([^\"]+)\"", text)
    if q:
        return q.group(1) or q.group(2)
    pct = re.search(r"-?\d+(?:\.\d+)?\s*%", text)
    if pct and "%" in str(prop.get("description") or ""):
        return pct.group().strip()
    return None


def make_fallback_planner(original):
    def planned_calls(ctl, query, specs):
        calls = original(ctl, query, specs)
        if calls:
            return calls
        for name, (spec, _am, _dr) in specs.items():
            params = spec.get("parameters") or {}
            args = {}
            for arg in params.get("required") or []:
                v = schema_extract((params.get("properties") or {}).get(arg) or {},
                                   query, arg)
                if v is not None:
                    args[arg] = v
            if args:
                return [{name: args}]
        return calls
    return planned_calls


# -- layer 2b: single-call merge ----------------------------------------------
def make_merge_planner(original):
    """When the checker's category is single-call, union the partial calls.

    The model often splits one request into several calls that each carry a
    subset of the arguments.  Merging keeps, per argument, the value that is
    grounded in the utterance, else the last non-empty one.
    """
    def planned_calls(ctl, query, specs):
        calls = original(ctl, query, specs)
        if len(calls) < 2:
            return calls
        names = [n for c in calls for n in c]
        name = max(set(names), key=names.count)
        low = query.lower()
        merged = {}
        for call in calls:
            for n, args in call.items():
                if n != name:
                    continue
                for a, v in args.items():
                    if v in (None, "", [], {}):
                        continue
                    cur = merged.get(a)
                    if cur is None or (str(v).lower() in low and str(cur).lower() not in low):
                        merged[a] = v
        return [{name: merged}]
    return planned_calls


# -- layer 2f: schema-mined value canonicalization ---------------------------
def make_canon_planner(original):
    import canon as _canon
    kinds = set(filter(None, os.environ.get("CANON_KINDS", "").split(",")))

    def planned_calls(ctl, query, specs):
        out = []
        for call in original(ctl, query, specs):
            (name, args), = call.items()
            spec = (specs.get(name) or (None,))[0] or {}
            props = (spec.get("parameters") or {}).get("properties") or {}
            newargs = {}
            for a, v in args.items():
                kind, outv = _canon.canonicalize_kind(v, a, props.get(a) or {})
                newargs[a] = outv if (kind in kinds) else v
            out.append({name: newargs})
        return out
    return planned_calls


# -- layer 2e: multiset collapse ---------------------------------------------
def make_collapse_planner(original):
    """Keep only calls that form a consistent multiset (all-or-one per arg)."""
    def planned_calls(ctl, query, specs):
        return certify(original(ctl, query, specs), specs)
    return planned_calls


# -- layer 2d: mention-boundary snapping --------------------------------------
def mention_lattice(text):
    """Maximal named/numeric/quoted spans of the utterance."""
    spans = set()
    for m in re.finditer(r"'[^']+'|\"[^\"]+\"", text):
        spans.add((m.start(), m.end(), m.group().strip("'\"")))
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]*|\d+))*", text):
        spans.add((m.start(), m.end(), m.group().strip()))
    for m in re.finditer(r"-?\d+(?:\.\d+)?(?:\s*[A-Za-z%²]+)?", text):
        spans.add((m.start(), m.end(), m.group().strip()))
    return sorted(spans)


def snap_value(value, text, arg, prop):
    """Extend or trim a bound value to a maximal mention when it partially
    overlaps one; leave a fully ungrounded value alone."""
    if not isinstance(value, str) or not value.strip():
        return value
    v = value.strip().lower()
    cands = []
    for a, b, m in mention_lattice(text):
        ml = m.lower()
        if v == ml:
            return value
        if v in ml or ml in v:
            cands.append((a, b, m))
    if not cands:
        return value
    containing = [c for c in cands if v in c[2].lower()]
    pool = containing or cands
    best = max(pool, key=lambda c: (len(c[2]), -_context_score(text, c[0], c[2], arg, prop)))
    return best[2]


def make_snap_planner(original):
    def planned_calls(ctl, query, specs):
        out = []
        for call in original(ctl, query, specs):
            (name, args), = call.items()
            spec = (specs.get(name) or (None,))[0] or {}
            props = (spec.get("parameters") or {}).get("properties") or {}
            out.append({name: {a: snap_value(v, query, a, props.get(a) or {})
                               for a, v in args.items()}})
        return out
    return planned_calls


# -- layer 3: provenance-constrained rebinding --------------------------------
import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_QUOTED = re.compile(r"'([^']+)'|\"([^\"]+)\"")
_CAP = re.compile(r"\b[A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]*|\d+))*")


def _tokens(s):
    return [t for t in re.findall(r"[a-z0-9]+", str(s).lower()) if len(t) > 1]


def _arg_vocab(arg, prop):
    return set(_tokens(arg)) | set(_tokens(prop.get("description") or ""))


def typed_mentions(text, arg, prop):
    """General mention candidates for one argument, from its declared type."""
    t = str(prop.get("type") or "string").lower()
    enum = prop.get("enum")
    out = []
    if enum:
        low = text.lower()
        out = [(low.find(str(e).lower()), str(e)) for e in enum
               if str(e).lower() in low]
    elif t in ("number", "integer", "float", "int"):
        out = [(m.start(), float(m.group()) if "." in m.group() else int(m.group()))
               for m in _NUM.finditer(text)]
    elif t == "boolean":
        if re.search(r"\b(true|yes|include|enable)\b", text, re.I):
            out = [(0, True)]
    elif t in ("array", "list"):
        items = prop.get("items") or {}
        inner = list(typed_mentions(text, arg, items))
        out = [(p, v) for p, v in inner]
    elif t == "object":
        out = []
    else:
        for m in _QUOTED.finditer(text):
            out.append((m.start(), m.group(1) or m.group(2)))
        for m in _CAP.finditer(text):
            s = m.group().strip()
            if s and s.lower() not in ("i", "the", "a", "an"):
                out.append((m.start(), s))
    # dedupe by value, keep first position
    seen, uniq = set(), []
    for p, v in sorted(out, key=lambda x: x[0]):
        key = json.dumps(v, default=str).lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append((p, v))
    return uniq


def _context_score(text, pos, value, arg, prop):
    vocab = _arg_vocab(arg, prop)
    window = text[max(0, pos - 60):pos + len(str(value)) + 60].lower()
    return sum(1 for w in vocab if w in window)


def rebind_call(call, text, specs):
    """Keep a bound value only if it is a mention of the utterance; otherwise
    replace it with the best-scoring typed mention for that argument."""
    (name, args), = call.items()
    spec = (specs.get(name) or (None,))[0] or {}
    props = (spec.get("parameters") or {}).get("properties") or {}
    req = (spec.get("parameters") or {}).get("required") or []
    low = re.sub(r"\s+", " ", text.lower())
    out = {}
    used = set()
    for arg, value in args.items():
        prop = props.get(arg) or {}
        mentions = typed_mentions(text, arg, prop)
        cur = str(value).lower().strip()
        grounded = bool(cur) and cur in low
        if grounded:
            out[arg] = value
            used.add(json.dumps(value, default=str).lower())
            continue
        best = None
        for pos, cand in mentions:
            key = json.dumps(cand, default=str).lower()
            if key in used:
                continue
            score = _context_score(text, pos, cand, arg, prop)
            if best is None or score > best[0]:
                best = (score, cand)
        if best is not None:
            out[arg] = best[1]
            used.add(json.dumps(best[1], default=str).lower())
        else:
            out[arg] = value
    # required arguments the call left empty: bind an unused mention
    for arg in req:
        if arg in out and out[arg] not in (None, "", [], {}):
            continue
        prop = props.get(arg) or {}
        best = None
        for pos, cand in typed_mentions(text, arg, prop):
            key = json.dumps(cand, default=str).lower()
            if key in used:
                continue
            score = _context_score(text, pos, cand, arg, prop)
            if best is None or score > best[0]:
                best = (score, cand)
        if best is not None:
            out[arg] = best[1]
            used.add(json.dumps(best[1], default=str).lower())
    return {name: out}


def make_provenance_planner(original):
    import bfcl_run as _bf
    def planned_calls(ctl, query, specs):
        calls = original(ctl, query, specs)
        return [rebind_call(c, query, specs) for c in calls]
    return planned_calls


# -- layer 2g: multi-view consistency binding --------------------------------
def _views(query):
    """Several readings of the same turn; the model binds each independently."""
    out = [query]
    pieces = coordination_pieces(query)
    tail = shared_context(query, pieces)
    if len(pieces) > 1:
        for piece in pieces:
            out.append((piece + " " + tail).strip())
            out.append(piece)
    out.append(tail)
    return [v for v in dict.fromkeys(out) if len(v.split()) >= 2]


def make_vote_planner(original):
    """Majority value per argument across independent views of one turn.

    The model is deterministic, so sampling self-consistency is unavailable;
    the views are different textual decompositions instead.  A value wins by
    frequency, ties broken by groundedness in the turn.
    """
    def planned_calls(ctl, query, specs):
        base = original(ctl, query, specs)
        pool = list(base)
        for view in _views(query):
            try:
                pool.extend(bo.calls_from_result(ctl.handle(view), specs))
            except Exception:
                continue
        if not pool:
            return base
        low = query.lower()
        by_fn = {}
        for call in pool:
            (name, args), = call.items()
            by_fn.setdefault(name, []).append(args)
        name = max(by_fn, key=lambda n: len(by_fn[n]))
        argsets = by_fn[name]
        voted = {}
        for arg in {a for x in argsets for a in x}:
            vals = [x.get(arg) for x in argsets if x.get(arg) is not None]
            if not vals:
                continue
            keys = {}
            for v in vals:
                key = json.dumps(v, sort_keys=True, default=str)
                keys.setdefault(key, [0, v])[0] += 1
            key = max(keys, key=lambda k: (keys[k][0], str(keys[k][1]).lower() in low))
            voted[arg] = keys[key][1]
        return [{name: voted}] + base[1:] if base and list(base[0])[0] == name else [{name: voted}]
    return planned_calls


# -- diagnostic (not a method): count ceiling --------------------------------
def make_count_oracle(original, instances, possible):
    """Force the emitted call count to the gold count (truncate or repeat).

    Error-analysis instrument, not a deployable method: it bounds how much
    of the loss is count planning versus argument binding.
    """
    queue = iter(instances)

    def planned_calls(ctl, query, specs):
        calls = original(ctl, query, specs)
        try:
            inst = next(queue)
        except StopIteration:
            return calls
        k = len(possible.get(inst.get("id")) or [])
        if k == 0 or not calls:
            return calls
        calls = calls[:k]
        while len(calls) < k:
            calls = calls + [dict(calls[-1])]
        return calls
    return planned_calls


# -- layer 3/4: propose + certify multiset ------------------------------------
PROTECT = None


def _protected_spans(text):
    """Proper-name and quoted spans an 'and' split must not cut through."""
    import re
    spans = []
    for m in re.finditer(r"'[^']+'|\"[^\"]+\"", text):
        spans.append((m.start(), m.end()))
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]*|\d+))*", text):
        spans.append((m.start(), m.end()))
    return spans


def _in_spans(pos, spans):
    return any(a < pos < b for a, b in spans)


def coordination_pieces(text):
    """Split a turn at top-level 'and'/','/';' that are not inside a name."""
    import re
    spans = _protected_spans(text)
    pieces, cur, last = [], [], 0
    for m in re.finditer(r"\s*(?:,\s*and|,|;|\band\b)\s*", text):
        if _in_spans(m.start(), spans):
            continue
        piece = text[last:m.start()].strip(" ,;")
        if piece:
            pieces.append(piece)
        last = m.end()
    tail = text[last:].strip(" ,;")
    if tail:
        pieces.append(tail)
    return pieces or [text]


def shared_context(text, pieces):
    """The trailing modifier a coordinated list shares (after a preposition)."""
    import re
    m = re.search(r"\b(?:of|with|for|in|on|at|from|to|between|using|by|over|under|within)\b[^,;]*$", text)
    return m.group().strip() if m else ""


def proposals(ctl, query, specs, base_calls):
    """Pool calls from several decompositions of the same turn."""
    out = list(base_calls)
    pieces = coordination_pieces(query)
    tail = shared_context(query, pieces)
    if len(pieces) > 1:
        for piece in pieces:
            for text in (piece, piece + " " + tail):
                try:
                    calls = bo.calls_from_result(ctl.handle(text), specs)
                except Exception:
                    calls = []
                out.extend(calls)
    if tail:
        try:
            out.extend(bo.calls_from_result(ctl.handle(tail), specs))
        except Exception:
            pass
    return out


def certify(calls, specs):
    """Keep a call multiset that is distinct and all-or-one per argument.

    For every argument name, its values across the kept calls are either one
    shared value (all calls) or all distinct (one per call).  A call that
    breaks both readings is dropped.  Required arguments must be present.
    """
    def sig(call):
        return json.dumps(call, sort_keys=True, default=str)

    def complete(call):
        for name, args in call.items():
            spec = (specs.get(name) or (None,))[0] or {}
            req = (spec.get("parameters") or {}).get("required") or []
            if any(a not in args for a in req):
                return False
        return True

    seen, out = set(), []
    for call in calls:
        if not call or sig(call) in seen:
            continue
        seen.add(sig(call))
        out.append(call)
    changed = True
    while changed and len(out) > 1:
        changed = False
        for arg in {a for c in out for args in c.values() for a in args}:
            vals = [args.get(arg) for c in out for args in c.values()
                    if arg in args]
            uniq = {json.dumps(v, default=str) for v in vals}
            if len(uniq) == len(vals) or len(uniq) == 1:
                continue
            # neither shared nor one-each: drop the minority-valued calls
            counts = {}
            for v in vals:
                key = json.dumps(v, default=str)
                counts[key] = counts.get(key, 0) + 1
            keep = max(counts, key=counts.get)
            out = [c for c in out
                   if all(json.dumps(args.get(arg), default=str) == keep
                          for args in c.values() if arg in args)]
            changed = True
            break
    return [c for c in out if complete(c)] or out


def make_propose_planner(original, transport=False):
    def planned_calls(ctl, query, specs):
        base = original(ctl, query, specs)
        pool = proposals(ctl, query, specs, base)
        cert = certify(pool, specs)
        if transport and cert:
            # k = max distinct values over arguments; position pairs calls
            ks = []
            for arg in {a for c in cert for args in c.values() for a in args}:
                vals = [args.get(arg) for c in cert for args in c.values()
                        if args.get(arg) is not None]
                ks.append(len({json.dumps(v, default=str) for v in vals}))
            k = max(ks) if ks else len(cert)
            if k > len(cert):
                cert = cert + [cert[-1]] * (k - len(cert))
            elif k < len(cert):
                cert = cert[:k]
        return cert
    return planned_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="", choices=["", "dev", "test"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bo._prepare_bfcl()
    import bfcl_run as _bf
    # isolate this arm's harness workdir: concurrent arms must not share it
    import tempfile
    bo.WORK = os.path.join(tempfile.gettempdir(), "bfcl_gap_%d" % os.getpid())
    bo.REG = os.path.join(bo.WORK, "registry.json")
    bo._setup_work()
    data_dir = bo._data_dir()
    instances = bo.load_instances(os.path.join(data_dir, "BFCL_v3_%s.json" % args.category))
    if args.split:
        instances = [inst for i, inst in enumerate(instances)
                     if (i % 2 == 0) == (args.split == "dev")]
    possible = bo.load_possible_answers(data_dir, args.category)
    if args.limit:
        instances = instances[:args.limit]
    layers = set(filter(None, args.layers.split(",")))

    orig_planned = bo.planned_calls
    orig_render = bo.render_call
    if "vote" in layers:
        bo.planned_calls = make_vote_planner(bo.planned_calls)
    if "canon" in layers:
        bo.planned_calls = make_canon_planner(bo.planned_calls)
    if "snap" in layers:
        bo.planned_calls = make_snap_planner(bo.planned_calls)
    if "fallback" in layers:
        bo.planned_calls = make_fallback_planner(bo.planned_calls)
    if "merge" in layers:
        bo.planned_calls = make_merge_planner(bo.planned_calls)
    if "provenance" in layers:
        bo.planned_calls = make_provenance_planner(bo.planned_calls)
    if "diag_count" in layers:
        bo.planned_calls = make_count_oracle(bo.planned_calls, instances, possible)
    if "canon" in layers:
        bo.planned_calls = make_canon_planner(bo.planned_calls)
    if "snap" in layers:
        bo.planned_calls = make_snap_planner(bo.planned_calls)
    if "fallback" in layers:
        bo.planned_calls = make_fallback_planner(bo.planned_calls)
    if "diag_count" in layers:
        bo.planned_calls = make_count_oracle(bo.planned_calls, instances, possible)
    if "collapse" in layers:
        bo.planned_calls = make_collapse_planner(bo.planned_calls)
    if "propose" in layers or "transport" in layers:
        bo.planned_calls = make_propose_planner(bo.planned_calls, transport="transport" in layers)
    if "coerce" in layers:
        bo.render_call = make_coerced_render(orig_render)
    if "prune" in layers:
        _bf._instance_specs = make_pruned_specs(
            _bf._instance_specs, instances, k=int(os.environ.get("PRUNE_K", "3")))
    try:
        got = bo.run_single_turn(args.category, instances, possible, data_dir, args.limit)
    finally:
        bo.planned_calls = orig_planned
        bo.render_call = orig_render
    with open(args.out, "w") as fh:
        json.dump({"category": args.category, "layers": sorted(layers),
                   "split": args.split,
                   "accuracy": got["accuracy"],
                   "correct_count": got["correct_count"],
                   "total_count": got["total_count"],
                   "error_types": got["error_types"], "rows": got["rows"]}, fh, indent=1)
    print(json.dumps({k: got[k] for k in ("category", "accuracy", "correct_count",
                                         "total_count", "error_types")}, indent=1))


if __name__ == "__main__":
    main()
