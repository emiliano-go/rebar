"""SchemaSpanDecode: derive the template alphabet from the tool schema.

Candidate 15 (pass3 README).  The failed SpanDecode result was a dictionary
transfer artifact: a 4-gram trie learned from intent targets covers only about
half of BFCL target bytes, and the prompt-derived trie is barely better.  Here
the template alphabet is generated per request from the instance's tool schema
(function names, argument names, enum/default literals, and the canonical JSON
punctuation around them), so the grammar knows the exact skeleton the call must
have before it sees the target.

Measured on the same 20 saved BFCL simple rows as static_metrics.py:
  * minimum-fallback segmentation (DP over pointer runs / template literals /
    one byte) for the intent trie, the prompt trie, and the schema alphabet;
  * a slot decomposition that separates structural bytes (schema must cover
    them) from argument-value bytes (pointer or fallback);
  * baseline argument EM of the saved byte-decoder calls against gold.

Run:
  TMPDIR=/data/agent-work/tmp .venv/bin/python schema_span.py
"""
from __future__ import annotations

import json
from collections import Counter

import common as C

MAX_SPAN = C.MAX_SPAN
TEMPLATE_N = C.TEMPLATE_N

# Canonical JSON punctuation emitted by canonical_calls() (sort_keys, compact
# separators).  Multi-byte entries only; the permissive variant adds the rest.
STRUCT_LITERALS = (
    '[{"', '{"', ':{"', '":{"', '":', '","', ',"', '":{', "},{", "},",
    '"}]', "]}", '"]', '"]}', '":"', '":null', '":true', '":false',
    '"}', '"}', "}]", "}]", '}}]', '}]', '},', ',"', '"}}]', '"},"',
)
STRUCT_LITERALS_1 = STRUCT_LITERALS + ('{', '}', '[', ']', '"', ',', ':')


def schema_literals(instance, min_len=2):
    """Every byte literal the schema itself guarantees, per request."""
    lits = set(STRUCT_LITERALS if min_len >= 2 else STRUCT_LITERALS_1)
    for fn in instance.get("function") or []:
        name = fn.get("name") or ""
        if name:
            lits.add('"%s":' % name)
            lits.add('"%s":{' % name)
            lits.add('[{"%s":' % name)
            lits.add('[{"%s":{' % name)
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        for arg, spec in props.items():
            lits.add('"%s":' % arg)
            lits.add(',"%s":' % arg)
            lits.add(',"%s":{' % arg)
            spec = spec or {}
            for key in ("enum", "examples"):
                for value in spec.get(key) or []:
                    lits.add(json.dumps(value, ensure_ascii=False,
                                        separators=(",", ":")))
            if "default" in spec:
                lits.add(json.dumps(spec["default"], ensure_ascii=False,
                                    separators=(",", ":")))
            if spec.get("type") == "boolean":
                lits.update(('true', 'false'))
            if spec.get("type") == "null":
                lits.add('null')
    return {lit for lit in lits if len(lit) >= min_len}


def parse_optimal(target, mapping, literals, max_len=MAX_SPAN):
    """Minimum-fallback segmentation: pointer span, schema literal, or byte."""
    n = len(target)
    inf = (10 ** 9, 10 ** 9)
    best = [inf] * (n + 1)
    choice = [None] * (n + 1)
    best[n] = (0, 0)
    by_first = {}
    for lit in literals:
        lit = lit.encode() if isinstance(lit, str) else lit
        by_first.setdefault(lit[:1], []).append(lit)
    for i in range(n - 1, -1, -1):
        opts = []
        if mapping[i] is not None:
            j = i + 1
            while (j < n and mapping[j] is not None
                   and mapping[j] == mapping[j - 1] + 1 and j - i < max_len):
                j += 1
            for length in range(2, j - i + 1):
                fb, st = best[i + length]
                opts.append((fb, st + 1, 0, ("ptr", i, length, mapping[i])))
        for lit in by_first.get(target[i:i + 1], ()):
            if target.startswith(lit, i):
                fb, st = best[i + len(lit)]
                opts.append((fb, st + 1, 1, ("tpl", i, len(lit), None)))
        fb, st = best[i + 1]
        opts.append((fb + 1, st + 1, 2, ("byte", i, 1, None)))
        best[i] = min(opts, key=lambda x: (x[0], x[1], x[2]))[:2]
        choice[i] = min(opts, key=lambda x: (x[0], x[1], x[2]))[3]
    segs = []
    i = 0
    while i < n:
        act = choice[i]
        segs.append(act)
        i += act[2]
    return segs


def seg_stats(segs):
    n = steps = tpl = ptr = fb = 0
    for name, _st, ln, _src in segs:
        n += ln
        steps += 1
        if name == "ptr":
            ptr += ln
        elif name == "tpl":
            tpl += ln
        else:
            fb += ln
    return {"target_bytes": n, "steps": steps, "bytes_per_step": n / max(1, steps),
            "template_bytes": tpl, "pointer_bytes": ptr, "fallback_bytes": fb,
            "fallback_rate": fb / max(1, n)}


def agg(vals):
    keys = ("target_bytes", "steps", "bytes_per_step", "template_bytes",
            "pointer_bytes", "fallback_bytes", "fallback_rate")
    return {k: sum(v[k] for v in vals) / len(vals) for k in keys}


def slot_decomposition(calls, prompt, schema_lits):
    """Bytes that are structure (schema), value copied from prompt, or value.

    Returns (structure_bytes, value_bytes, value_in_prompt_bytes,
    value_bytes_by_arg) for one row.
    """
    structure = value = copied = 0
    per_arg = Counter()
    raw = bytes(prompt)
    for call in calls:
        for name, args in (call or {}).items():
            structure += len(('"%s":{' % name).encode()) + 2  # wrapper + closing
            for arg, val in (args or {}).items():
                structure += len(('"%s":' % arg).encode()) + 1  # comma
                vb = json.dumps(val, ensure_ascii=False,
                                separators=(",", ":")).encode()
                value += len(vb)
                per_arg[arg] += len(vb)
                if vb in raw:
                    copied += len(vb)
    return structure, value, copied, per_arg


def main():
    train = C.read_jsonl(C.INTENT_DIR + "/train.jsonl")
    entries, _ = C.build_template_entries([r["target"] for r in train])
    base = set(entries)

    saved = json.load(open(C.BFCL_SAVED))["rows"]["simple"][:20]
    inst = C.read_jsonl(C.BFCL_DATA + "/BFCL_v3_simple.json")
    gold = {r["id"]: r["ground_truth"]
            for r in C.read_jsonl(C.BFCL_DATA + "/gold_simple.json")}
    by_id = {r["id"]: r for r in inst}

    buckets = {k: [] for k in (
        "intent_trie", "prompt_trie", "schema_literals",
        "schema_plus_prompt", "schema_literals_permissive",
        "schema_no_pointer", "schema_min3")}
    slots = Counter()
    base_matched = base_total = 0
    rows = 0
    for row in saved:
        if row["id"] not in by_id:
            continue
        rows += 1
        instance = by_id[row["id"]]
        prompt = C.compact_bfcl_prompt(instance).encode()
        target = C.canonical_calls(row.get("calls") or []).encode()
        mapping = C.align_target_to_prompt(prompt, target)
        prompt_grams = {prompt[i:i + TEMPLATE_N]
                        for i in range(len(prompt) - TEMPLATE_N + 1)}
        s2 = schema_literals(instance, 2)
        s1 = schema_literals(instance, 1)
        no_ptr = [None] * len(target)
        variants = {
            "intent_trie": (base, mapping),
            "prompt_trie": (base | prompt_grams, mapping),
            "schema_literals": (s2, mapping),
            "schema_plus_prompt": (s2 | prompt_grams, mapping),
            "schema_literals_permissive": (s1, mapping),
            "schema_no_pointer": (s2, no_ptr),
            "schema_min3": ({lit for lit in s2 if len(lit) >= 3}, mapping),
        }
        for key, (lits, m) in variants.items():
            buckets[key].append(seg_stats(parse_optimal(target, m, lits)))
        st, val, copied, per_arg = slot_decomposition(
            row.get("calls") or [], prompt, s2)
        slots["structure_bytes"] += st
        slots["value_bytes"] += val
        slots["value_in_prompt_bytes"] += copied
        for arg, n in per_arg.items():
            slots["arg_" + arg] += n
        m, t, _e = C.argument_em(row.get("calls") or [], gold.get(row["id"], []))
        base_matched += m
        base_total += t

    out = {
        "rows": rows,
        "schema_literals_per_row": None,
        "baseline_arg_matched": base_matched,
        "baseline_arg_total": base_total,
        "baseline_arg_em": base_matched / max(1, base_total),
        "slot_decomposition": {
            "structure_bytes": slots["structure_bytes"],
            "value_bytes": slots["value_bytes"],
            "value_in_prompt_bytes": slots["value_in_prompt_bytes"],
            "value_copy_rate": slots["value_in_prompt_bytes"] / max(1, slots["value_bytes"]),
            "structure_share": slots["structure_bytes"] / max(1, slots["structure_bytes"] + slots["value_bytes"]),
        },
    }
    for key, vals in buckets.items():
        out[key] = agg(vals)
    json.dump(out, open("schema_results.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
