#!/usr/bin/env python3
"""Offline replay of selection gates over one traced multi-view run.

Reads the report + trace like analyze.py, then scores several gate variants
against the SAME candidate pools, so a rule change can be compared without
re-running the 500 cases.  A variant returns the answer a question would get
(the base triple unless it overrides/fills); EM is recomputed with the
harness's own normalizer.  The replayed default must reproduce the measured
final answer to make the comparison trustworthy.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, os.path.join(REPO, "model"))
sys.path.insert(0, REPO)
import longmemeval_run as L  # noqa: E402
from organ.consumer import multiview as MV  # noqa: E402


def em(pred, gold):
    if not pred or gold is None:
        return 0
    return L.em_f1(str(pred), [gold])[0]


def load(report, trace):
    d = json.load(open(report, encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("variant", "baseline") == "baseline"]
    by_q = {}
    for r in rows:
        by_q.setdefault(" ".join(r["question"].split()), r)
    recs = {}
    for line in open(trace, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        q = " ".join((rec.get("q") or "").split())
        if q in by_q:
            recs[q] = rec
    out = []
    for q, rec in recs.items():
        row = by_q[q]
        if row.get("abst"):
            continue  # EM is defined on answerable rows; abstention is
                      # reported separately by analyze.py
        out.append({"row": row, "rec": rec})
    return out


def cands(rec):
    out = []
    for c in rec.get("candidates") or []:
        out.append(MV.Candidate(
            value=c.get("value") or "", view=c.get("view") or "",
            confidence=float(c.get("confidence") or 0),
            authority=int(c.get("authority") or 0),
            slots=frozenset(c.get("slots") or ()),
            support=int(c.get("support") or 0),
            verdict=c.get("verdict") or "", ok=bool(c.get("ok")),
            checks=dict(c.get("checks") or {}),
            detail=dict(c.get("detail") or {})))
    return out


def base_of(rec):
    status = rec.get("base_status") or "abstain"
    return (status, rec.get("base") or "", None)


def replay(item, rule):
    rec = item["rec"]
    row = item["row"]
    base = base_of(rec)
    pool = MV.Pool(base=base)
    pool.candidates = cands(rec)
    pool.views = dict(rec.get("views") or {})
    got = rule(pool, row["question"]) if rule else MV.select(
        pool, row["question"], {})
    if isinstance(got, tuple) and got[0] == "answer":
        return got[1]
    return base[1] if base[0] == "answer" else ""


def base_rule(*_a):
    return None


def default_rule(pool, q):
    return MV.select(pool, q, {})


def gate(pool, q, *, allow_override=None, fill=None, min_support=1,
         require_accept=False, agree=False):
    """A select() variant; allow_override/fill are view sets."""
    base = pool.base
    status = base[0] if base else "abstain"
    base_val = pool.base_value()
    dem = MV.demands(q)
    out = []
    for c in pool.candidates:
        if not c.value or MV._echo(c.value, q):
            continue
        if MV._refusal(c.value) and status not in ("abstain", "error"):
            continue
        if not c.ok or c.support < min_support:
            continue
        if require_accept and c.verdict != "accept":
            continue
        if agree and sum(1 for d in pool.candidates if d.key() == c.key()) < 2:
            continue
        if status == "answer":
            if allow_override is not None and c.view not in allow_override:
                continue
            if c.authority <= MV.AUTHORITY.get("reader", 3):
                continue
        else:
            if fill is not None and c.view not in fill:
                continue
            if not MV._type_match(c.value, dem):
                continue
        out.append(c)
    if not out:
        return None
    out.sort(key=lambda c: (-(c.authority + c.support + c.confidence), c.view))
    return ("answer", out[0].value, ("", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("trace")
    args = ap.parse_args()
    items = load(args.report, args.trace)
    variants = {}
    variants["base"] = lambda p, q: base_rule()
    variants["default"] = default_rule
    variants["override_cons"] = lambda p, q: gate(p, q, allow_override={
        "consensus"}, fill={"consensus", "state"})
    variants["override_agg_syn"] = lambda p, q: gate(
        p, q, allow_override={"aggregate", "synthesis"}, fill={"consensus"})
    variants["fill_cons_state"] = lambda p, q: gate(
        p, q, allow_override={"aggregate", "synthesis"},
        fill={"consensus", "state"})
    variants["fill_agree"] = lambda p, q: gate(
        p, q, allow_override={"aggregate", "synthesis"},
        fill={"consensus", "state", "aggregate", "synthesis"}, agree=True)
    variants["fill_accept2"] = lambda p, q: gate(
        p, q, allow_override={"aggregate", "synthesis"},
        fill={"consensus", "state", "aggregate", "synthesis"},
        require_accept=True, min_support=2)
    variants["fill_none"] = lambda p, q: gate(
        p, q, allow_override={"aggregate", "synthesis"}, fill=set())
    variants["no_override"] = lambda p, q: gate(
        p, q, allow_override=set(), fill={"consensus", "state"})
    print("%-18s %6s %6s %5s %5s" % ("rule", "EM", "delta", "gain", "loss"))
    b = [em(replay(i, variants["base"]), i["row"]["gold"]) for i in items]
    for name, rule in variants.items():
        v = [em(replay(i, rule), i["row"]["gold"]) for i in items]
        gain = sum(1 for x, y in zip(v, b) if x and not y)
        loss = sum(1 for x, y in zip(v, b) if y and not x)
        print("%-18s %.4f %+.4f %5d %5d"
              % (name, sum(v) / len(v), sum(v) / len(v) - sum(b) / len(b),
                 gain, loss))
    # sanity: the replayed default must equal the measured final answer
    same = sum(1 for i in items
               if replay(i, variants["default"]) == (i["row"]["pred"] or ""))
    print("default replay matches measured answer on %d/%d" % (same, len(items)))


if __name__ == "__main__":
    main()
