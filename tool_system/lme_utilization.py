#!/usr/bin/env python3
"""Coverage x utilization for a LongMemEval report.

The coverage question and the reader question are separate, and a single EM
number conflates them.  This module takes one ``longmemeval_run.py`` report
plus the dataset it ran on and reports the 2x2:

* ``covered`` - every session the dataset marks as evidence reached the
  answer's final evidence package;
* ``correct`` - the case's EM is 1.

Conditional on covered, the fraction correct is the utilization.  A run that
raises coverage and leaves utilization flat has moved the retrieval wall and
not the reader wall, and this report says so in one line instead of leaving it
to be inferred from an unchanged average.

A session is evidence when any of its turns carries ``has_answer``.  The
retrieved sessions are read from the answer result: the ``source`` list (one
entry per packed session, ``sNNN.md``) and the ``evidence`` rows' ``doc_id``.
Both are what the answer actually carried, so a case counts as covered only
when every gold session is in that set - any-gold coverage is reported beside
it because it is the weaker claim.

Every failure is bucketed by an observable feature of the prediction, never
by question id: empty, gold contained but not exact, number mismatch, some
token overlap, no overlap, wrong answer kind.  Oracle headroom per bucket is
the count of cases a bucket's own repair could recover, not a promise.

CLI:
  python3 lme_utilization.py RESULTS.json [--cases LONGMEMEVAL.json]
                              [--examples 5] [--json OUT.json]
"""
import argparse
import collections
import json
import os
import re
import sys

DEFAULT_CASES = os.environ.get("REBAR_LME_DATA", "")


# ---- dataset -----------------------------------------------------------

def load_cases(path=None):
    target = path or DEFAULT_CASES
    if not target:
        raise ValueError(
            "Set REBAR_LME_DATA or pass --cases with the LongMemEval oracle path")
    with open(target, encoding="utf-8") as fh:
        return json.load(fh)


def case_index(cases):
    return {str(c.get("question_id")): c for c in cases or []}


def gold_sessions(case):
    """Indices of the sessions that hold at least one evidence turn."""
    out = set()
    for i, sess in enumerate((case or {}).get("haystack_sessions") or []):
        if any(isinstance(t, dict) and t.get("has_answer") for t in sess or []):
            out.add(i)
    return out


def gold_turns(case):
    """The evidence turns themselves, as text."""
    out = []
    for sess in (case or {}).get("haystack_sessions") or []:
        for turn in sess or []:
            if isinstance(turn, dict) and turn.get("has_answer"):
                out.append(str(turn.get("content") or ""))
    return out


# ---- what the answer carried -------------------------------------------

_SESSION_RE = re.compile(r"^s(\d+)(?:\.md)?$")


def _session_of(name):
    m = _SESSION_RE.match(str(name or "").strip())
    return int(m.group(1)) if m else None


def answer_sessions(row):
    """Session indices the answer's own result carried.

    ``source`` is a list of file names for a document answer and a plain
    string for a memory answer; only the list form names sessions.  The
    ``evidence`` rows repeat the same provenance as doc ids, so both are
    unioned (a memory answer has no evidence rows and stays empty).
    """
    res = (row or {}).get("result") or {}
    out = set()
    src = res.get("source")
    if isinstance(src, list):
        for name in src:
            got = _session_of(name)
            if got is not None:
                out.add(got)
    for ev in res.get("evidence") or []:
        if isinstance(ev, dict):
            got = _session_of(ev.get("doc_id"))
            if got is not None:
                out.add(got)
    return out


# ---- one case ----------------------------------------------------------

def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _number(text):
    return re.fullmatch(r"-?\d+(?:\.\d+)?", str(text or "").strip().replace(",", ""))


def _kind(text):
    s = str(text or "").strip()
    if not s:
        return "empty"
    if _number(s):
        return "number"
    if re.search(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", s) or re.search(
            r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
            s, re.I):
        return "date"
    if re.match(r"^(?:yes|no)\b", s, re.I) and len(s.split()) <= 4:
        return "boolean"
    if len(s.split()) > 8 or "," in s:
        return "list"
    return "entity"


def bucket(row, covered):
    """The observable failure class of one case."""
    if row.get("abst"):
        return "abstention_correct" if row.get("ok") else "abstention_missed"
    if row.get("em"):
        # A correct answer without the gold evidence in the package is a
        # leak/coincidence, not a win: keep it separate from covered wins.
        return "correct" if covered else "correct_uncovered"
    if not covered:
        return "not_covered"
    pred, gold = str(row.get("pred") or ""), str(row.get("gold") or "")
    if not pred.strip():
        return "covered_empty"
    if row.get("em_alt"):
        # The declared-alternative gold matched: the answer is right in
        # substance and the headline EM is a normalization artifact.
        return "covered_grader_alt"
    if row.get("contains_gold"):
        return "covered_gold_contained"
    pk, gk = _kind(pred), _kind(gold)
    if gk == "number" or pk == "number":
        return "covered_number_mismatch"
    if gk != pk and gk != "entity":
        return "covered_wrong_kind"
    if _tokens(pred) & _tokens(gold):
        return "covered_partial_overlap"
    return "covered_no_overlap"


def case_record(row, case=None):
    case = case or {}
    gold = gold_sessions(case)
    got = answer_sessions(row)
    covered = bool(gold) and gold <= got
    rec = {
        "qid": row.get("qid"), "type": row.get("type"),
        "abst": bool(row.get("abst")), "em": int(row.get("em") or 0),
        "f1": round(float(row.get("f1") or 0), 4),
        "em_alt": int(row.get("em_alt") or 0),
        "contains_gold": int(row.get("contains_gold") or 0),
        "pred": str(row.get("pred") or ""), "gold": str(row.get("gold") or ""),
        "gold_sessions": sorted(gold), "answer_sessions": sorted(got),
        "covered": covered, "any_gold": bool(gold & got),
        "session_recall": (len(gold & got) / len(gold)) if gold else 0.0,
        "status": row.get("status"), "reason": row.get("reason"),
        "tool": row.get("tool"),
    }
    rec["bucket"] = bucket(row, covered)
    return rec


# ---- aggregate ---------------------------------------------------------

def _avg(values):
    return sum(values) / len(values) if values else 0.0


def analyze(report, cases=None, examples=5):
    rows = report if isinstance(report, list) else report.get("rows") or []
    by_qid = case_index(cases) if cases is not None else {}
    recs = []
    for row in rows:
        case = by_qid.get(str(row.get("base_qid") or row.get("qid")))
        recs.append(case_record(row, case))
    ans = [r for r in recs if not r["abst"]]
    covered = [r for r in ans if r["covered"]]

    def block(rs):
        cov = [r for r in rs if r["covered"]]
        return {
            "n": len(rs),
            "any_gold": sum(1 for r in rs if r["any_gold"]),
            "all_gold": len(cov),
            "session_recall": _avg([r["session_recall"] for r in rs]),
            "correct": sum(r["em"] for r in rs),
            "covered_correct": sum(r["em"] for r in cov),
            "covered_accuracy": (sum(r["em"] for r in cov) / len(cov)
                                 if cov else 0.0),
            "uncovered_correct": sum(r["em"] for r in rs if not r["covered"]),
            "em": _avg([r["em"] for r in rs]),
            "f1": _avg([r["f1"] for r in rs]),
        }

    per_type = {}
    for t in sorted({r["type"] for r in ans}):
        per_type[t] = block([r for r in ans if r["type"] == t])
    buckets = collections.Counter(r["bucket"] for r in ans)
    # Headroom, measured not promised: a covered failure whose gold is
    # already in the prediction needs only a selection/normalization fix;
    # a partial-overlap one needs composition; a number mismatch needs
    # arithmetic.  Each count is what that repair alone could recover.
    headroom = {
        "grader_alt": sum(1 for r in covered
                          if r["bucket"] == "covered_grader_alt"),
        "gold_contained": sum(1 for r in covered
                              if r["bucket"] == "covered_gold_contained"),
        "number_mismatch": sum(1 for r in covered
                               if r["bucket"] == "covered_number_mismatch"),
        "partial_overlap": sum(1 for r in covered
                               if r["bucket"] == "covered_partial_overlap"),
        "wrong_kind": sum(1 for r in covered
                          if r["bucket"] == "covered_wrong_kind"),
        "empty": sum(1 for r in covered
                     if r["bucket"] == "covered_empty"),
        "no_overlap": sum(1 for r in covered
                          if r["bucket"] == "covered_no_overlap"),
    }
    bad = [r for r in covered if not r["em"]]
    bad.sort(key=lambda r: (r["type"], -float(r["f1"]), str(r["qid"])))
    return {
        "n": len(recs), "n_answerable": len(ans),
        "overall": block(ans), "per_type": per_type,
        "buckets": dict(sorted(buckets.items())),
        "headroom": headroom,
        "examples": bad[:int(examples)],
    }


def print_analysis(result, stream=sys.stdout):
    def out(fmt, *args):
        print(fmt % args, file=stream)

    o = result["overall"]
    out("LME UTILIZATION n=%d answerable=%d", result["n"],
        result["n_answerable"])
    out("  all-gold covered %d/%d (%.3f)  any-gold %d  session recall %.3f",
        o["all_gold"], o["n"], o["all_gold"] / max(1, o["n"]),
        o["any_gold"], o["session_recall"])
    out("  correct %d  covered-correct %d  covered accuracy %.3f  "
        "uncovered-correct %d", o["correct"], o["covered_correct"],
        o["covered_accuracy"], o["uncovered_correct"])
    out("  EM %.4f  F1 %.4f", o["em"], o["f1"])
    out("  buckets %s", ", ".join("%s=%d" % kv
                                 for kv in result["buckets"].items()))
    out("  covered-failure headroom %s", ", ".join(
        "%s=%d" % kv for kv in result["headroom"].items()))
    out("  %-26s %-4s %-5s %-8s %-8s %-8s", "type", "n", "cov",
        "cov-acc", "em", "recall")
    for t, b in result["per_type"].items():
        out("  %-26s %-4d %-5d %-8.3f %-8.4f %-8.3f", t, b["n"],
            b["all_gold"], b["covered_accuracy"], b["em"],
            b["session_recall"])
    for e in result["examples"]:
        out("  [%s] %s covered=%s bucket=%s", e["type"], e["qid"],
            e["covered"], e["bucket"])
        out("    gold: %s", e["gold"][:160])
        out("    pred: %s", e["pred"][:160].replace("\n", " "))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    with open(args.report, encoding="utf-8") as fh:
        report = json.load(fh)
    result = analyze(report, load_cases(args.cases), examples=args.examples)
    print_analysis(result)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
