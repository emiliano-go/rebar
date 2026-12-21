#!/usr/bin/env python3
"""C4 verification: precision and coverage of each canonicalizer on the
official BFCL gold alternatives.

For every gold argument and every transform, the candidate set is every
distinct value the transform produces from any turn span (deduplicated, so a
value reachable from ten spans counts once).  A candidate is *good* when it is
one of the argument's accepted alternatives, *bad* otherwise.  A transform is
useful for an argument when it produces at least one good candidate while the
argument's first alternative was not already a literal span.

No transform reads gold; the comparison happens after generation.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transforms as X  # noqa: E402

DATA = os.environ.get("BFCL_OFFICIAL_DATA", (
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"))
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "java",
        "javascript"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm(s):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", str(s)).lower().replace("'", '"')


def turn_text(inst):
    msgs = inst["question"][0]
    users = [m.get("content", "") for m in msgs if m.get("role") == "user"]
    return users[-1] if users else ""


def spans(text):
    words = text.split()
    out = set()
    for i in range(len(words)):
        for n in range(1, 7):
            if i + n > len(words):
                break
            out.add(" ".join(words[i:i + n]))
    return out


def alts(v, prop):
    if isinstance(v, list):
        if str(prop.get("type") or "").lower() in ("array", "list", "tuple",
                                                  "arraylist"):
            return v or [[]]
        return [x for sub in v for x in (sub if isinstance(sub, list) else [sub])]
    return [v]


def key(v):
    return json.dumps(v, sort_keys=True, default=str)


def main():
    agg = defaultdict(Counter)
    for cat in CATS:
        qpath = os.path.join(DATA, "BFCL_v3_%s.json" % cat)
        apath = os.path.join(DATA, "possible_answer", "BFCL_v3_%s.json" % cat)
        if not (os.path.exists(qpath) and os.path.exists(apath)):
            continue
        insts = load(qpath)
        answers = {d["id"]: d["ground_truth"] for d in load(apath)}
        for inst in insts:
            gold = answers.get(inst["id"])
            if not gold:
                continue
            specs = {f["name"]: f for f in inst["function"]}
            text = turn_text(inst)
            sp = spans(text)
            for g in gold:
                (fn, args), = g.items()
                spec = specs.get(fn) or {}
                props = (spec.get("parameters") or {}).get("properties") or {}
                for arg, raw in args.items():
                    prop = props.get(arg) or {}
                    av = alts(raw, prop)
                    accepted = {key(a) for a in av}
                    literal = any(norm(a) and norm(a) in norm(text) for a in av)
                    for fnx in X.VERIFIED + X.WEAK:
                        is_weak = fnx in X.WEAK
                        cands = set()
                        for s in sp:
                            try:
                                got = fnx(s, prop) if fnx in (X.x_percent, X.x_si) \
                                    else fnx(s)
                            except Exception:
                                got = None
                            if got:
                                cands.add(key(got[1]))
                        if not cands:
                            continue
                        good = cands & accepted
                        bad = cands - accepted
                        name = ("weak:" if is_weak else "") + (
                            fnx.__name__[2:])
                        c = agg[name]
                        c["args_with_candidates"] += 1
                        c["good"] += len(good)
                        c["bad"] += len(bad)
                        c["arg_hit"] += 1 if good else 0
                        c["arg_useful"] += 1 if (good and not literal) else 0
                        c["cand"] += len(cands)

    rows = []
    print("%-22s %6s %5s %5s %8s %8s" % ("transform", "args", "hit", "useful",
                                        "good", "prec"))
    for name, c in sorted(agg.items()):
        prec = c["good"] / max(1, c["good"] + c["bad"])
        print("%-22s %6d %5d %5d %8d %8.3f"
              % (name, c["args_with_candidates"], c["arg_hit"],
                 c["arg_useful"], c["good"], prec))
        rows.append({"transform": name, **c, "precision": prec})
    out = os.path.join(HERE, "results", "canon-probe.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
