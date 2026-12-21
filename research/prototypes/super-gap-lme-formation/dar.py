#!/usr/bin/env python3
"""Differential Answer Rehearsal (DAR) probe.

For a selected operand set and operator, ablate one operand at a time and
re-execute. The flip set is the answer's causal support. Question: is stability
(fraction of ablations that leave the answer unchanged) an unsupervised
correctness signal?

Uses only the oracle evidence sessions and the gold for scoring after the
answer is computed. CPU-only, deterministic.
"""
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import bind  # noqa: E402

DATA = bind.DATA


def generic_atoms(case):
    """All numeric atoms with a unit inferred from the surrounding words."""
    out = []
    for sid, turns, date in zip(case["haystack_session_ids"], case["haystack_sessions"], case["haystack_dates"]):
        for ti, t in enumerate(turns):
            text = t["content"]
            for m in re.finditer(r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hours?|minutes?)", text):
                if m.group(1):
                    v, unit = float(m.group(1).replace(",", "")), "money"
                else:
                    v, unit = float(m.group(2).replace(",", "")), m.group(3).rstrip("s")
                sent = [x for x in re.split(r"(?<=[.!?])\s+", text) if m.group(0) in x]
                out.append(dict(v=v, unit=unit, sid=sid, date=date, role=t.get("role", "user"),
                                sent=sent[0] if sent else text, obj=bind.obj_phrase(sent[0] if sent else text, m.start(), m.end()), ti=ti))
    return out


def prior_ops(q):
    return bind.prior(q)


def execute(op, sel):
    o = bind.outputs(sel)
    if op in o:
        return o[op]
    for k in ("sumu", "sum", "nu", "n", "max", "latest", "diff"):
        if k in o:
            return o[k]
    return None


def auc(pairs):
    """AUC of stability separating correct from incorrect."""
    pos = [s for s, c in pairs if c]
    neg = [s for s, c in pairs if not c]
    if not pos or not neg:
        return None
    wins = sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(1 for a in pos for b in neg if a == b)
    return wins / (len(pos) * len(neg))


def main():
    D = json.load(open(DATA))
    cases = []
    for r in D:
        g = bind.canon_num(r["answer"])
        if not g:
            continue
        A = generic_atoms(r)
        if not A:
            continue
        cases.append((r, g, A, bind.sterms(r["question"])))
    cases.sort(key=lambda c: str(c[0]["question_id"]))
    split = int(len(cases) * 0.4)
    for part, rows in (("dev", cases[:split]), ("test", cases[split:]), ("all", cases)):
        pairs = []
        stable_more = Counter = {"stable": [0, 0], "unstable": [0, 0]}
        for r, (g, unit), A, qt in rows:
            sel = bind.select("sess", A, qt)
            if not sel:
                continue
            op = prior_ops(r["question"])[0]
            v = execute(op, sel)
            if v is None:
                continue
            flips = 0
            for i in range(len(sel)):
                sub = sel[:i] + sel[i + 1:]
                v2 = execute(op, sub)
                if v2 is None or abs(v2 - v) > 0.51:
                    flips += 1
            stab = 1 - flips / max(1, len(sel))
            ok = abs(v - g) <= max(0.51, 0.01 * abs(g))
            pairs.append((stab, ok))
            stable_more["stable" if flips == 0 else "unstable"][0] += ok
            stable_more["stable" if flips == 0 else "unstable"][1] += 1
        acc = sum(c for _, c in pairs) / max(1, len(pairs))
        print("%-4s n=%3d acc=%.3f AUC(stability)=%s  stable=%s unstable=%s" % (
            part, len(pairs), acc,
            ("%.3f" % auc(pairs)) if auc(pairs) is not None else "n/a",
            "%d/%d" % (stable_more["stable"][0], stable_more["stable"][1]),
            "%d/%d" % (stable_more["unstable"][0], stable_more["unstable"][1])))


if __name__ == "__main__":
    main()
