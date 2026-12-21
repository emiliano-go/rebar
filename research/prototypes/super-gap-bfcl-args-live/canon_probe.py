#!/usr/bin/env python3
"""Does the canonicalizer change any gold-accepted value on official rows?

Applied to the *model's* stored values would need a rerun; here we check the
canonicalizer's coverage and safety on gold alternatives: a transform is
useful if it maps some non-accepted spelling to an accepted one, and safe if
it never maps an accepted value to a different one.
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import canon

DATA = "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

def alts(v):
    if isinstance(v, list) and v and all(isinstance(x, list) for x in v):
        return [x for sub in v for x in sub]
    return v if isinstance(v, list) else [v]

def main():
    c = collections.Counter()
    for cat in ["simple", "multiple", "parallel", "parallel_multiple",
                "java", "javascript", "live_simple", "live_multiple"]:
        q = {d["id"]: d for d in load(DATA + f"/BFCL_v3_{cat}.json")}
        a = {d["id"]: d["ground_truth"] for d in load(DATA + f"/possible_answer/BFCL_v3_{cat}.json")}
        for i, inst in q.items():
            if i not in a: continue
            specs = {f["name"]: f for f in inst["function"]}
            for g in a[i]:
                (fn, args), = g.items()
                props = ((specs.get(fn) or {}).get("parameters") or {}).get("properties") or {}
                for k, v in args.items():
                    av = alts(v)
                    if not av: continue
                    prop = props.get(k) or {}
                    # one representative alternative, canonicalized
                    kind, out = canon.canonicalize_kind(av[0], k, prop)
                    if out == av[0]:
                        c["unchanged"] += 1
                        continue
                    c["changed"] += 1
                    if any(str(out) == str(x) for x in av):
                        c["good:" + kind] += 1
                    else:
                        c["bad:" + kind] += 1
    print(dict(c))

if __name__ == "__main__":
    main()
