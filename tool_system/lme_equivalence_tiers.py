#!/usr/bin/env python3
"""Tiered answer equivalence: exact, canonical, then the judge's residual.

EM is a lower bound that punishes a valid paraphrase, and one generative
judge is a noisy upper bound.  This module measures the middle: how much of
the gap between the two is a *canonical* equivalence - the same value written
differently (number word vs digit, a unit converted, a date in another
format, a list in another order, one answer contained in the other, a shared
number).  It is an internal diagnostic, not the official scorer: the
official EM/F1 and the official judge are untouched, and every tier says
which rule justified it.

    python3 lme_equivalence_tiers.py REPORT.json [--judge LABELS.tsv]

REPORT.json is a qa_bench report (summary + rows); LABELS.tsv is
``qid<TAB>yes|no[<TAB>reason]`` from an independent judge.  With labels, the
residual is cross-tabulated: a row that no canonical rule explains but the
judge accepts is the judge's unexplained leniency, and a row that a canonical
rule explains but the judge rejects is where the judge is stricter than
equivalence.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import longmemeval_run as L  # noqa: E402
from core_py import answer_semantics as S  # noqa: E402

TIERS = ("T1-exact", "T2-canonical", "T3-residual")
# The T2 rules, in the order a reader should trust them: a converted unit is
# stronger evidence than a shared number.
RULES = ("date", "unit", "number-words", "list", "containment", "numeric")

_MONTH = {name: i + 1 for i, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
_YMD = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_DMY = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b")
_MD = re.compile(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?"
                 % "|".join(_MONTH), re.I)
_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(%s)(?:,?\s+(\d{4}))?"
                 % "|".join(_MONTH), re.I)


def _date(text):
    """The first date in text as (year, month, day), or None."""
    m = _YMD.search(text)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DMY.search(text)
    if m:
        # dd/mm/yyyy is the archive's own order (session headers)
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = _MD.search(text)
    if m:
        return (int(m.group(3) or 0), _MONTH[m.group(1).lower()],
                int(m.group(2)))
    m = _DM.search(text)
    if m:
        return (int(m.group(3) or 0), _MONTH[m.group(2).lower()],
                int(m.group(1)))
    return None


_WORDLIST = ("zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven"
             "|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
             "|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty"
             "|ninety|hundred|thousand|million")
_NUMRUN = re.compile(r"\b(?:%s)(?:[-\s]+(?:and[-\s]+)?(?:%s))*\b"
                     % (_WORDLIST, _WORDLIST), re.I)


def _as_digits(text):
    """Every spelled cardinal as a digit ('two months' -> '2 months')."""
    def one(match):
        value = S.words_to_number(match.group(0))
        return match.group(0) if value is None else str(value)
    return _NUMRUN.sub(one, text)


def _as_words(text):
    """Every small integer as a word ('2 months' -> 'two months')."""
    return re.sub(r"(?<![\w.])(\d{1,6})(?![\w.])",
                  lambda m: S.number_to_words(int(m.group(1))), text)


_YEAR = re.compile(r"^(?:19|20)\d\d$")


def _numbers(text):
    """Numeric values, thousands separators removed, calendar years out.

    A shared year ('2023' in two different dates) is not numeric agreement.
    """
    out = []
    for raw in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w.])", text):
        value = raw.replace(",", "").rstrip(".")
        if value and not _YEAR.match(value):
            out.append(value)
    return out


def _items(text):
    """A list answer as a multiset of normalized items, or None."""
    parts = [p.strip() for p in re.split(r",|;|\band\b", text) if p.strip()]
    if len(parts) < 2:
        return None
    return sorted(L.norm(p) for p in parts)


def _containment(pred, gold):
    p, g = L.norm(pred).split(), L.norm(gold).split()
    if not p or not g:
        return False
    short, long_ = (g, p) if len(g) <= len(p) else (p, g)
    return any(long_[i:i + len(short)] == short
               for i in range(len(long_) - len(short) + 1))


def _unit_agreement(pred, gold):
    qp, qg = S.quantities(pred), S.quantities(gold)
    if len(qp) != 1 or len(qg) != 1:
        return False
    a, b = qp[0], qg[0]
    if a.dim != b.dim:
        return False
    return abs(a.value - b.value) < 1e-9 if a.unit == b.unit else \
        S.convert(b.value, b.unit, a.unit) == a.value


def equivalence(pred, gold):
    """{'tier': ..., 'rules': [...]} for one prediction/reference pair.

    T1 is the official normalized exact match.  T2 is any canonical rule:
    the same date, the same measure, the same number written as a word,
    the same list, one answer contained in the other, or a shared number.
    A pair no rule explains is the T3 residual - what only a judge can
    decide.
    """
    pred, gold = str(pred or ""), str(gold or "")
    if L.em_f1(pred, [gold])[0]:
        return {"tier": "T1-exact", "rules": ["exact"]}
    rules = []
    dp, dg = _date(pred), _date(gold)
    if dp and dg and dp == dg:
        rules.append("date")
    if _unit_agreement(pred, gold):
        rules.append("unit")
    pn, gn = L.norm(pred), L.norm(gold)
    if pn and gn and (_as_digits(pn) == _as_digits(gn)
                      or _as_words(pn) == _as_words(gn)):
        rules.append("number-words")
    ip, ig = _items(pred), _items(gold)
    if ip and ig and ip == ig:
        rules.append("list")
    if _containment(pred, gold):
        rules.append("containment")
    np_, ng = _numbers(pred), _numbers(gold)
    if set(np_) & set(ng):
        rules.append("numeric")
    return {"tier": "T2-canonical" if rules else "T3-residual",
            "rules": rules}


def tally(rows, labels=None):
    """Per-type tier counts and the T2 rule histogram over answerable rows."""
    out = {"n": 0, "tiers": {t: 0 for t in TIERS}, "rules": {r: 0 for r in RULES},
           "per_type": {}, "residual": {}}
    labels = labels or {}
    for row in rows:
        if row.get("abst"):
            continue
        pred, gold = str(row.get("pred") or ""), str(row.get("gold") or "")
        got = equivalence(pred, gold)
        out["n"] += 1
        out["tiers"][got["tier"]] += 1
        for rule in got["rules"]:
            out["rules"][rule] = out["rules"].get(rule, 0) + 1
        block = out["per_type"].setdefault(
            row.get("type") or "?",
            {t: 0 for t in TIERS} | {"n": 0})
        block["n"] += 1
        block[got["tier"]] += 1
        label = labels.get(row.get("qid"))
        if label is not None:
            key = "%s/%s" % (got["tier"], "judge-yes" if label == "yes"
                             else "judge-no")
            out["residual"][key] = out["residual"].get(key, 0) + 1
    return out


def read_labels(path):
    """qid -> yes/no from a TSV of ``qid<TAB>label[<TAB>reason]``."""
    labels = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in ("yes", "no"):
                labels[parts[0]] = parts[1]
    return labels


def print_tally(report, stream=sys.stdout):
    n = report["n"] or 1
    print("EQUIVALENCE answerable=%d" % report["n"], file=stream)
    for tier in TIERS:
        print("  %-14s %4d  %.4f" % (tier, report["tiers"][tier],
                                    report["tiers"][tier] / n), file=stream)
    print("  T2 rules: " + ", ".join(
        "%s=%d" % (r, report["rules"].get(r, 0)) for r in RULES
        if report["rules"].get(r)), file=stream)
    for name, block in sorted(report["per_type"].items()):
        print("  %-28s n=%3d T1=%3d T2=%3d T3=%3d"
              % (name, block["n"], block["T1-exact"], block["T2-canonical"],
                 block["T3-residual"]), file=stream)
    if report["residual"]:
        print("  residual x judge:", file=stream)
        for key, count in sorted(report["residual"].items()):
            print("    %-24s %d" % (key, count), file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", help="qa_bench report JSON")
    ap.add_argument("--judge", default=None,
                    help="independent judge labels TSV (qid, yes/no)")
    args = ap.parse_args(argv)
    with open(args.report, encoding="utf-8") as fh:
        data = json.load(fh)
    labels = read_labels(args.judge) if args.judge else None
    print_tally(tally(data.get("rows") or [], labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
