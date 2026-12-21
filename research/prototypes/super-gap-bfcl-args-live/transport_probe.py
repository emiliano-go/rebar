#!/usr/bin/env python3
"""Probe: typed-mention transport planner for BFCL parallel, scored by the
official AST checker. No model involved: the single offered function is known,
so the question is whether a general typed mention extractor + multiset
transport can beat the 3M model's binder on the same rows.
"""
import json, os, re, sys, collections, types
DATA = os.environ.get("BFCL_DATA") or "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"
sys.path.insert(0, "/data/agent-work/bfcl-venv/lib/python3.14/site-packages")

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

NUM = re.compile(r"-?\d+(?:\.\d+)?")
WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
CAP = re.compile(r"\b[A-Z][A-Za-z0-9&'.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&'.\-]*|\d+))*")
QUOTED = re.compile(r"'([^']+)'|\"([^\"]+)\"")

def numbers(text):
    out = []
    for m in NUM.finditer(text):
        out.append((m.start(), float(m.group()) if "." in m.group() else int(m.group()), m.group()))
    return out

def quoted(text):
    return [(m.start(), m.group(1) or m.group(2)) for m in QUOTED.finditer(text)]

def caps(text):
    out = []
    for m in CAP.finditer(text):
        s = m.group().strip()
        if s.lower() in ("i",): continue
        out.append((m.start(), s))
    return out

def mentions_for(arg, schema, text):
    t = str((schema.get("properties", {}).get(arg) or {}).get("type") or "string").lower()
    desc = str((schema.get("properties", {}).get(arg) or {}).get("description") or "")
    enum = (schema.get("properties", {}).get(arg) or {}).get("enum")
    if enum:
        low = text.lower()
        return [(low.find(str(e).lower()), str(e)) for e in enum if str(e).lower() in low]
    if t in ("number", "integer", "float", "int"):
        return [(p, v) for p, v, _ in numbers(text)]
    if t == "boolean":
        return [(0, True)] if re.search(r"\b(true|yes|enable|include)\b", text, re.I) else []
    # string: prefer quoted, then capitalized runs, then bare words after a
    # preposition that names this argument
    q = quoted(text)
    if q: return q
    c = [(p, s) for p, s in caps(text)]
    return c

def plan(inst, text):
    spec = inst["function"][0]
    schema = spec.get("parameters") or {}
    props = schema.get("properties") or {}
    req = schema.get("required") or list(props)
    vals = {}
    for a in req:
        m = mentions_for(a, schema, text)
        # dedupe preserving order
        seen, out = set(), []
        for p, v in m:
            key = str(v).lower()
            if key in seen: continue
            seen.add(key); out.append((p, v))
        vals[a] = out
    counts = [len(v) for v in vals.values() if v]
    k = max(counts) if counts else 1
    calls = []
    for i in range(k):
        args = {}
        for a, vs in vals.items():
            if not vs: continue
            args[a] = vs[i][1] if len(vs) >= k else vs[0][1]
        calls.append({spec["name"]: args})
    return calls

def main():
    q = load(DATA + "/BFCL_v3_parallel.json")
    a = {d["id"]: d["ground_truth"] for d in load(DATA + "/possible_answer/BFCL_v3_parallel.json")}
    if "bfcl_eval.constants.model_config" not in sys.modules:
        stub = types.ModuleType("bfcl_eval.constants.model_config")
        class _C: underscore_to_dot = False
        stub.MODEL_CONFIG_MAPPING = {"rebar": _C()}
        sys.modules["bfcl_eval.constants.model_config"] = stub
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    ok = 0; errs = collections.Counter(); rows = []
    for inst in q:
        text = " ".join(m["content"] for m in inst["question"][0] if m["role"] == "user")
        calls = plan(inst, text)
        chk = ast_checker(inst["function"], calls, a.get(inst["id"], []), "Python", "parallel", "rebar")
        good = bool(chk.get("valid"))
        ok += good
        if not good: errs[chk.get("error_type") or "invalid"] += 1
        rows.append({"id": inst["id"], "valid": good, "error_type": chk.get("error_type") or "", "calls": calls})
    print(json.dumps({"category": "parallel", "accuracy": ok / len(q), "correct": ok, "n": len(q),
                      "errors": dict(errs)}, indent=1))
    with open("transport_probe_parallel.json", "w") as fh:
        json.dump(rows, fh)
if __name__ == "__main__":
    main()
