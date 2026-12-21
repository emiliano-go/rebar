#!/usr/bin/env python3
"""Copy-span recoverability of the real Rebar 3.08M arm's BFCL arguments.

Reads the arm JSON written by run_gap.py (official checker result per row) and
asks, per gold argument:

  * did the arm bind the argument, and is the bound value accepted?
  * is the bound value a span of the turn (copy) or invented bytes?
  * when it is wrong, was a gold alternative copyable (span ceiling)?
  * what argument EM would a perfect span selector reach, and what would a
    pointer with the measured top-1 accuracy reach?

Argument equivalence follows the official ast_checker rules (string
standardization; exact type for numbers; elementwise for lists; recursive for
dicts).  No arm output is modified and no row is re-scored here.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import span_study as S  # noqa: E402

DATA = os.environ.get("BFCL_OFFICIAL_DATA", (
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"))
CATS = ["simple", "multiple", "parallel", "parallel_multiple"]
PTR_TOP1 = float(os.environ.get("PTR_TOP1", "0"))  # measured pointer accuracy


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm(s):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", str(s)).lower().replace("'", '"')


def turn_text(inst):
    msgs = inst["question"][0]
    users = [m.get("content", "") for m in msgs if m.get("role") == "user"]
    return users[-1] if users else ""


def prop_of(spec, arg):
    params = spec.get("parameters") or {}
    return (params.get("properties") or {}).get(arg) or {}


def declared(prop):
    return str(prop.get("type") or "any").lower()


def alts(v, prop):
    if isinstance(v, list):
        if declared(prop) in ("array", "list", "tuple", "arraylist"):
            return v or [[]]
        return [x for sub in v for x in (sub if isinstance(sub, list) else [sub])]
    return [v]


# -- official-equivalence value comparison -----------------------------------
def same_value(got, want, prop):
    t = declared(prop)
    if isinstance(want, str) or isinstance(got, str):
        return isinstance(got, str) and norm(got) == norm(want)
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) == type(want) and got == want
    if isinstance(want, (int, float)):
        return type(got) == type(want) and got == want
    if isinstance(want, list):
        return (isinstance(got, list) and len(got) == len(want)
                and all(same_value(g, w, prop.get("items") or {})
                        for g, w in zip(got, want)))
    if isinstance(want, dict):
        return (isinstance(got, dict) and set(got) == set(want)
                and all(same_value(got[k], want[k],
                                   (prop.get("properties") or {}).get(k) or {})
                        for k in want))
    return got == want


def accepted(got, av, prop):
    return any(same_value(got, a, prop) for a in av)


def span_available(av, turn_norm):
    for a in av:
        if isinstance(a, str) and norm(a) and norm(a) in turn_norm:
            return True
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            for m in re.finditer(r"-?\d+(?:\.\d+)?", turn_norm):
                try:
                    if float(m.group()) == float(a):
                        return True
                except ValueError:
                    pass
        if isinstance(a, list) and span_available(a, turn_norm):
            return True
    return False


def best_call(calls, fn):
    for c in calls:
        if fn in c:
            return c[fn]
    return None


def main():
    totals = defaultdict(Counter)
    per_arg = []
    for cat in CATS:
        path = os.path.join(HERE, "results", "arm-%s.json" % cat)
        if not os.path.exists(path):
            print("SKIP %s: no arm file" % cat)
            continue
        arm = json.load(open(path))
        answers = {d["id"]: d["ground_truth"] for d in load(
            os.path.join(DATA, "possible_answer", "BFCL_v3_%s.json" % cat))}
        insts = {d["id"]: d for d in load(
            os.path.join(DATA, "BFCL_v3_%s.json" % cat))}
        c = Counter()
        for row in arm["rows"]:
            inst = insts.get(row["id"])
            gold = answers.get(row["id"])
            if not inst or not gold:
                continue
            specs = {f["name"]: f for f in inst["function"]}
            turn = turn_text(inst)
            tn = norm(turn)
            study_turn = S.Turn(turn)
            scratch = Counter()
            calls = row.get("calls") or []
            c["rows"] += 1
            c["rows_valid"] += 1 if row["valid"] else 0
            all_ok = True
            for g in gold:
                (fn, args), = g.items()
                spec = specs.get(fn) or {}
                got = best_call(calls, fn)
                if got is None:
                    c["calls_missing"] += 1
                    all_ok = False
                for arg, raw in args.items():
                    prop = prop_of(spec, arg)
                    av = alts(raw, prop)
                    literal = span_available(av, tn)
                    covered = literal or any(
                        S.represent(a, prop, study_turn, scratch)[0] != "free"
                        for a in av)
                    c["args"] += 1
                    c["spanceiling"] += 1 if covered else 0
                    c["spanceiling_literal"] += 1 if literal else 0
                    if got is None or arg not in got:
                        c["missing"] += 1
                        c["spanceiling_and_wrong"] += 1 if covered else 0
                        all_ok = False
                        continue
                    val = got[arg]
                    ok = accepted(val, av, prop)
                    is_span = False
                    if isinstance(val, str) and norm(val) and norm(val) in tn:
                        is_span = True
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        is_span = any(
                            float(m.group()) == float(val)
                            for m in re.finditer(r"-?\d+(?:\.\d+)?", tn))
                    elif isinstance(val, list):
                        is_span = all(
                            isinstance(x, str) and norm(x) in tn for x in val) \
                            if val else False
                    c["correct" if ok else "wrong"] += 1
                    c["span" if is_span else "invented"] += 1
                    c["correct_span" if (ok and is_span) else
                      "correct_invented" if ok else
                      "wrong_span" if is_span else "wrong_invented"] += 1
                    if ok and not is_span:
                        # a strict copy grammar may only emit representable
                        # values; how many of the arm's good inventions survive?
                        lvl = S.represent(val, prop, study_turn, scratch)[0]
                        c["invented_ok_" + lvl] += 1
                    c["spanceiling_and_wrong"] += 1 if (covered and not ok) else 0
                    if not ok:
                        all_ok = False
                    per_arg.append({"category": cat, "id": row["id"],
                                    "arg": arg, "type": declared(prop),
                                    "correct": ok, "span": is_span,
                                    "gold_span": covered,
                                    "gold_literal": literal})
            c["call_em"] += 1 if all_ok else 0
        totals[cat] = c
        print("%-18s rows=%3d valid=%3d args=%4d correct=%4d (%.1f%%) "
              "span=%4d invented=%4d | wrong_span=%3d wrong_inv=%3d "
              "spanceil_wrong=%3d callEM=%3d"
              % (cat, c["rows"], c["rows_valid"], c["args"], c["correct"],
                 100.0 * c["correct"] / max(1, c["args"]), c["span"],
                 c["invented"], c["wrong_span"], c["wrong_invented"],
                 c["spanceiling_and_wrong"], c["call_em"]))

    t = Counter()
    for c in totals.values():
        t.update(c)
    print("\nTOTAL args=%d correct=%d (%.2f%%)  span=%d (%.1f%% of emitted) "
          "invented=%d" % (t["args"], t["correct"],
                           100.0 * t["correct"] / max(1, t["args"]),
                           t["span"], 100.0 * t["span"] / max(1, t["span"] + t["invented"]),
                           t["invented"]))
    print("  P(correct | span)    = %.3f" % (
        t["correct_span"] / max(1, t["correct_span"] + t["wrong_span"])))
    print("  P(correct | invented)= %.3f" % (
        t["correct_invented"] / max(1, t["correct_invented"] + t["wrong_invented"])))
    print("  gold arg has a copyable alternative: %d/%d = %.3f"
          % (t["spanceiling"], t["args"], t["spanceiling"] / max(1, t["args"])))
    print("  wrong args that a perfect span selector could fix: %d/%d"
          % (t["spanceiling_and_wrong"], t["wrong"] + t["missing"]))
    if PTR_TOP1:
        proj = (t["correct"] + PTR_TOP1 * t["spanceiling_and_wrong"]) / max(1, t["args"])
        print("  projected arg EM at pointer top-1=%.3f: %.3f (from %.3f)"
              % (PTR_TOP1, proj, t["correct"] / max(1, t["args"])))
    out = os.path.join(HERE, "results", "arm-probe.json")
    with open(out, "w") as fh:
        json.dump({"categories": {k: dict(v) for k, v in totals.items()},
                   "total": dict(t), "args": per_arg}, fh, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
