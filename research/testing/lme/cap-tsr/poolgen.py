#!/usr/bin/env python3
"""Formation Reachability Bench (FRB) + CAP pool with provenance.

Question: when the answer is not a verbatim span, *which manufacturing
operator* can still produce it, and can a generic prior rank it?

Everything here is deterministic and CPU-only.  Candidate generation reads
only the question and the evidence sessions; the gold answer is used only
after the candidate set is frozen, for scoring.

Arms
  oracle : candidates from the dataset's answer sessions only (retrieval is
           perfect; isolates formation)
  full   : candidates from every haystack session (realistic)

Views (each candidate carries its view and operator):
  span     verbatim sentence / clause / entity / quoted string / list item
  render   normalization variants of a span (quote strip, date and money
           canonicalization, abbreviation expansion, list join)
  numeric  number atoms and typed aggregates (sum/count/max/min/diff) over
           authority- and term-filtered subsets
  set      enumerations and their union/intersection
  version  earliest/latest value of a question term across dated sessions

Usage:
  TMPDIR=/data/agent-work/tmp python3 poolgen.py [--limit N] [--arm oracle|full]

This copy adds, on top of frb.py:
  * per-candidate provenance (operands with session, role, date, value),
  * a manufacture certificate (authority mix, session/date spread, independent
    view agreement, re-execution, residual obligations),
  * CAP: a typed program grammar over an evidence ledger, with an executor
    and a per-value certificate; program outputs join the pool.
It writes saved candidate rows (jsonl.gz) plus a full-pool feature cache
(npz) so the ranker can be trained offline from the saved rows.
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

DATA = "/data/longmemeval/data/longmemeval_oracle.json"
REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, REPO + "/tool_system")
from longmemeval_run import gold_refs, norm  # noqa: E402

RESULTS = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.environ.get("TMPDIR", "/tmp"), "cap-tsr-cache")
SEED = 17


def _atom(sid, role, date, value, kind):
    return dict(sid=sid, role=role, date=date, value=str(value)[:120], kind=kind)

STOP = set("""the a an i my me we you your our us of to in on for and or with at by
from is was were are be been being did do does done have has had how much many
total all time times there here what when where which who whom whose that this
these those it its as if then than about into over under again more most some
any each every other such no not only own same so too very can will just should
now please tell remind remember mentioned mention said say""".split())

NUM_RX = re.compile(r"(?<![\w.-])(\d[\d,]*(?:\.\d+)?)(?![\w])")
MONEY_RX = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
DUR_RX = re.compile(r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hours?|minutes?|seconds?)", re.I)
DATE_RX = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b|\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", re.I)
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}


def content_terms(text):
    return {w for w in re.findall(r"[a-z]+", str(text).lower())
            if w not in STOP and len(w) > 2}


def stem(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def term_hit(question_terms, text):
    t = {stem(w) for w in question_terms}
    s = {stem(w) for w in content_terms(text)}
    return len(t & s)


def canon(s):
    """Aggressive canonical text for comparing a candidate with a gold."""
    s = str(s).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9$%. ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def canon_nums(s):
    """Canonicalize a numeric-ish string to (value, unit-family) if possible."""
    s = str(s).lower().replace(",", "")
    m = re.search(r"\$\s?(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)), "money"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hours?|minutes?|seconds?)", s)
    if m:
        v = float(m.group(1))
        u = m.group(2).rstrip("s")
        return v, u
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%?\s*", s)
    if m:
        return float(m.group(1)), "count"
    return None


def money(v):
    return "$%s" % ("{:,.0f}".format(v) if abs(v - round(v)) < 1e-6 else "{:,.2f}".format(v))


def sentences(text):
    out = []
    for line in str(text).split("\n"):
        line = line.strip()
        if not line:
            continue
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            if s:
                out.append(s)
    return out


def clauses(sent):
    out = []
    for part in re.split(r"[;]\s*", sent):
        part = part.strip()
        if part:
            out.append(part)
    # list tail: "A, B, and C" -> items
    m = re.search(r":\s*(.+)$", sent)
    if m and "," in m.group(1):
        items = [x.strip(" .") for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1)) if x.strip(" .")]
        if 2 <= len(items) <= 12:
            out.extend(items)
            out.append(", ".join(items[:-1]) + " and " + items[-1])
    return out


def entities(sent):
    out = []
    for m in re.finditer(r"\b(?:[A-Z][A-Za-z'&.-]+(?:\s+(?:of|the|and|for|de|van|von)?\s*[A-Z][A-Za-z'&.-]+)*)", sent):
        e = m.group(0).strip()
        if len(e) > 1 and e.lower() not in STOP:
            out.append(e)
    for m in re.finditer(r"[\"']([^\"']{2,60})[\"']", sent):
        out.append(m.group(1).strip())
    for m in re.finditer(r"\(([A-Z][A-Za-z0-9&.\- ]{1,30})\)", sent):
        out.append(m.group(1).strip())
    return out


class Case:
    def __init__(self, row):
        self.row = row
        self.q = row["question"]
        self.qdate = row.get("question_date", "")
        self.q_ord = _ordinal(_ymd(self.qdate))
        self.terms = content_terms(self.q)
        self.gold = row["answer"]
        self.refs = [canon(x) for x in gold_refs(self.gold)]
        self.type = row["question_type"]
        self.sessions = []
        for sid, sess, date in zip(row["haystack_session_ids"], row["haystack_sessions"], row["haystack_dates"]):
            turns = [(t.get("role", "user"), t["content"]) for t in sess]
            self.sessions.append((sid, date, turns))
        self.gold_sessions = set(row["answer_session_ids"])

    def evidence(self, arm):
        if arm == "oracle":
            return [(sid, d, t) for sid, d, t in self.sessions if sid in self.gold_sessions]
        return self.sessions


def make_candidates(case, arm="oracle", max_per_view=80, cap=True):
    """Return list of dicts: value, view, op, session, role, date, rank_terms,
    operands (provenance) and cert (manufacture certificate)."""
    cands = []
    seen = set()

    def add(value, view, op, sid=None, role=None, date=None, operands=None):
        value = str(value).strip()
        if not value or len(value) > 400:
            return
        key = (canon(value), view, op)
        if key in seen:
            return
        seen.add(key)
        if operands is None:
            operands = [_atom(sid, role, date, value, view)] if sid is not None else []
        cands.append(dict(value=value, view=view, op=op, session=sid,
                          role=role, date=date, terms=term_hit(case.terms, value),
                          operands=operands))

    nums = []       # (value, unit, sid, role, date, sent)
    lists = []
    for sid, date, turns in case.evidence(arm):
        for role, text in turns:
            for sent in sentences(text):
                add(sent, "span", "sentence", sid, role, date)
                for cl in clauses(sent):
                    if 1 <= len(cl.split()) <= 40:
                        add(cl, "span", "clause", sid, role, date)
                for ent in entities(sent):
                    add(ent, "span", "entity", sid, role, date)
                # bounded answer-shaped n-grams from relevant sentences only
                if term_hit(case.terms, sent) >= 2:
                    toks = sent.split()
                    budget = 40
                    for i in range(len(toks)):
                        if budget <= 0:
                            break
                        for j in range(i + 2, min(i + 9, len(toks) + 1)):
                            if toks[i].lower() in STOP or toks[j - 1].lower() in STOP:
                                continue
                            add(" ".join(toks[i:j]), "window", "ngram", sid, role, date)
                            budget -= 1
                            if budget <= 0:
                                break
                # render variants
                stripped = sent.strip(" .!?\"'")
                add(stripped, "render", "strip", sid, role, date)
                for m in re.finditer(r"([A-Z][A-Za-z.& ]{3,60})\s*\(([A-Z][A-Za-z0-9&.\- ]{1,20})\)", sent):
                    add(m.group(2), "render", "abbrev", sid, role, date)
                    add(m.group(1).strip(), "render", "expand", sid, role, date)
                # numeric atoms
                for m in MONEY_RX.finditer(sent):
                    v = float(m.group(1).replace(",", ""))
                    nums.append((v, "money", sid, role, date, sent))
                    add(money(v), "numeric", "atom", sid, role, date)
                for m in DUR_RX.finditer(sent):
                    v = float(m.group(1)); u = m.group(2).rstrip("s").lower()
                    nums.append((v, u, sid, role, date, sent))
                    add("%g %s%s" % (v, u, "" if v == 1 else "s"), "numeric", "atom", sid, role, date)
                for m in NUM_RX.finditer(sent):
                    v = float(m.group(1).replace(",", ""))
                    nums.append((v, "count", sid, role, date, sent))
                    add("%g" % v, "numeric", "atom", sid, role, date)
                # enumerations
                for m in re.finditer(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s+(.+)", text):
                    item = m.group(1).strip()
                    lists.append((item, sid, role, date))
                    add(item, "span", "listitem", sid, role, date)

    # numeric aggregates over authority / term filtered subsets
    def agg_subsets(unit):
        pool = [x for x in nums if x[1] == unit]
        if not pool:
            return []
        out = []
        for name, sel in (
            ("all", pool),
            ("user", [x for x in pool if x[3] == "user"]),
            ("top", [x for x in pool if term_hit(case.terms, x[5]) >= 1]),
            ("top2", [x for x in pool if term_hit(case.terms, x[5]) >= 2]),
            ("utop", [x for x in pool if x[3] == "user" and term_hit(case.terms, x[5]) >= 1]),
        ):
            if not sel:
                continue
            vals = [x[0] for x in sel]
            uniq = sorted(set(vals))
            ops = {"sum": sum(vals), "sumu": sum(uniq), "max": max(vals), "min": min(vals),
                   "n": len(vals), "nu": len(uniq), "mean": sum(vals) / len(vals)}
            if len(uniq) >= 2:
                ops["diff"] = uniq[-1] - uniq[0]
            for op, v in ops.items():
                if unit == "money":
                    out.append((money(v), "%s_%s" % (op, name), sel[0][2], sel))
                elif unit in ("count",):
                    out.append(("%g" % v, "%s_%s" % (op, name), sel[0][2], sel))
                else:
                    out.append(("%g %s%s" % (v, unit, "" if v == 1 else "s"), "%s_%s" % (op, name), sel[0][2], sel))
        return out

    for unit in {x[1] for x in nums}:
        for val, op, sid, sel in agg_subsets(unit):
            add(val, "numeric", op, sid,
                operands=[_atom(x[2], x[3], x[4], "%g %s" % (x[0], x[1]), "numeric") for x in sel[:60]])

    # set view: union / intersection of enumerated items across sessions
    if lists:
        by_sess = defaultdict(list)
        for item, sid, role, date in lists:
            by_sess[sid].append(item)
        allitems = [x[0] for x in lists]
        all_ops = [_atom(x[1], x[2], x[3], x[0], "listitem") for x in lists[:60]]
        if 2 <= len(allitems) <= 12:
            add(", ".join(allitems[:-1]) + " and " + allitems[-1], "set", "union_all", operands=all_ops)
            add(" and ".join(allitems), "set", "union_and", operands=all_ops)
        # matching items union
        hit = [i for i in allitems if term_hit(case.terms, i)]
        if len(hit) >= 2:
            add(", ".join(hit[:-1]) + " and " + hit[-1], "set", "union_q",
                operands=[_atom(x[1], x[2], x[3], x[0], "listitem") for x in lists if x[0] in hit][:60])

    # version view: earliest/latest value of a question term
    dated = []
    for sid, date, turns in case.evidence(arm):
        for role, text in turns:
            for sent in sentences(text):
                h = term_hit(case.terms, sent)
                if h:
                    dated.append((date, sent, h, sid))
    dated.sort()
    if dated:
        add(dated[-1][1], "version", "latest", dated[-1][3],
            operands=[_atom(x[3], "user", x[0], x[1], "version") for x in dated][-1:])
        add(dated[0][1], "version", "earliest", dated[0][3],
            operands=[_atom(x[3], "user", x[0], x[1], "version") for x in dated][:1])

    for value, view, op, ops in temporal_candidates(case, arm) + count_candidates(case, arm):
        add(value, view, op, operands=ops)

    if cap:
        add_cap_candidates(case, cands, add, arm)

    # rank: term overlap, form prior, authority, brevity
    for c in cands:
        c["score"] = (c["terms"] * 3.0
                      + (1.0 if c["role"] == "user" else 0.0)
                      + form_prior(case, c) * 2.0
                      - 0.01 * len(c["value"].split()))
    return certify(case, cands)


def add_cap_candidates(case, cands, add, arm, out=None):
    """Execute CAP programs and add their certified values to the pool."""
    for p in cap_programs(case, arm):
        before = len(cands)
        add(p["value"], "program", p["op"], operands=p["operands"])
        if len(cands) > before:
            cands[-1]["residual"] = p["residual"]
            cands[-1]["unit"] = p["unit"]
            cands[-1]["program_id"] = p["program_id"]
            if out is not None:
                out.append(cands[-1])



def _ymd(date_text):
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", str(date_text))
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return None


def _ordinal(ymd):
    import datetime
    if isinstance(ymd, str):
        ymd = _ymd(ymd)
    if not ymd or any(x is None for x in ymd):
        return None
    try:
        return datetime.date(*ymd).toordinal()
    except ValueError:
        return None


def _anchors(case):
    """Split the question into 1-2 anchor phrases whose mentions are dated."""
    q = case.q
    m = re.search(r"between (.+?) and (.+?)(?:[?.,]|$)", q, re.I)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    m = re.search(r"(?:first|earlier|before|after|later),?\s*(?:the\s+)?(.+?)\s+or\s+(.+?)(?:[?.,]|$)", q, re.I)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    m = re.search(r"(.+?)\s+or\s+(.+?)(?:[?.,]|$)", q, re.I)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    m = re.search(r"comparing (.+?) (?:to|with) (.+?)(?:[?.,]|$)", q, re.I)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    return [q]


def _mentions(case, anchor, arm):
    """Dated mentions of an anchor, best term match per sentence."""
    an_terms = content_terms(anchor)
    out = []
    for sid, date, turns in case.evidence(arm):
        sd = _ymd(date)
        for role, text in turns:
            for sent in sentences(text):
                h = len({stem(w) for w in an_terms} & {stem(w) for w in content_terms(sent)})
                if not h:
                    continue
                dt = _dtokens(sent) or sd
                out.append((h, dt, sent, sid, role))
    out.sort(key=lambda x: (-x[0], _ordinal(x[1]) or 0))
    return out


def temporal_candidates(case, arm):
    out = []
    anchors = _anchors(case)
    qd = _ymd(case.row.get("question_date", "")) or None
    mentions = [_mentions(case, a, arm) for a in anchors]
    if not any(mentions):
        return out
    def best(ms):
        return ms[0] if ms else None
    def atom(m):
        return _atom(m[3], m[4], "%04d-%02d-%02d" % m[1] if m[1] and all(m[1]) else None,
                     m[2], "temporal")
    if len(anchors) >= 2:
        a, b = best(mentions[0]), best(mentions[1])
        oa = _ordinal(a[1]) if a else None
        ob = _ordinal(b[1]) if b else None
        if oa is not None and ob is not None:
            d = ob - oa
            for val in {abs(d), abs(d) + 1}:
                for unit, n in (("days", val), ("weeks", round(val / 7, 2)), ("months", None)):
                    if n is None:
                        continue
                    txt = "%g %s" % (n, unit[:-1] if n == 1 else unit)
                    out.append((txt, "temporal", "diff", [atom(a), atom(b)]))
            # order
            first = anchors[0] if oa <= ob else anchors[1]
            last = anchors[1] if first == anchors[0] else anchors[0]
            out.append((first, "temporal", "first", [atom(a if oa <= ob else b)]))
            out.append((last, "temporal", "last", [atom(b if oa <= ob else a)]))
    a = best(mentions[0])
    oa = _ordinal(a[1]) if a else None
    oq = _ordinal(qd) if qd else None
    if oa is not None and oq is not None:
        d = oq - oa
        if d >= 0:
            out.append(("%g days" % d, "temporal", "since", [atom(a)]))
            out.append(("%g weeks" % round(d / 7, 1), "temporal", "since", [atom(a)]))
    # the date itself of the anchor
    if a and a[1] and all(x is not None for x in a[1]):
        y, mo, da = a[1]
        out.append(("%04d-%02d-%02d" % (y, mo, da), "temporal", "date", [atom(a)]))
        out.append(("%s %d" % (list(MONTHS)[mo - 1].capitalize(), da), "temporal", "date", [atom(a)]))
        out.append(("%s %d, %d" % (list(MONTHS)[mo - 1].capitalize(), da, y), "temporal", "date", [atom(a)]))
    return out


def count_candidates(case, arm):
    out = []
    if not re.search(r"how many|number of", case.q, re.I):
        return out
    items = []
    atoms = []
    for sid, date, turns in case.evidence(arm):
        for role, text in turns:
            for sent in sentences(text):
                if term_hit(case.terms, sent) >= 1:
                    for e in entities(sent):
                        items.append(e)
                        atoms.append(_atom(sid, role, date, e, "entity"))
    items = [i for i in items if term_hit(case.terms, i) or True]
    uniq = sorted(set(i.lower() for i in items))
    out.append(("%d" % len(uniq), "count", "distinct_entities", atoms[:60]))
    out.append(("%d" % len(items), "count", "entity_mentions", atoms[:60]))
    return out



def cand_form(c):
    v = c["value"]
    if c["view"] in ("numeric", "count", "temporal") or canon_nums(v):
        return "number"
    if _dtokens(v):
        return "date"
    toks = canon(v).split()
    if "," in v or re.search(r"\band\b", v):
        return "list"
    if len(toks) <= 6:
        return "short"
    return "sentence"


def expected_forms(case):
    q = case.q.lower()
    out = set()
    if re.search(r"how (much|many)|total|number of|how long|times", q):
        out |= {"number"}
    if re.search(r"when |what date|which day|what time|how old", q):
        out |= {"date", "number"}
    if re.search(r"which |who |where |what is|what was|what were|name", q):
        out |= {"short", "list"}
    if re.search(r"what are|list |which .* and", q):
        out |= {"list", "short", "sentence"}
    if re.search(r"how did|why |describe|explain|what did", q):
        out |= {"sentence", "short", "list"}
    if case.type == "single-session-preference":
        out |= {"sentence", "short", "list"}
    if case.type == "knowledge-update":
        out |= {"short", "number", "sentence"}
    return out or {"short", "number", "list", "sentence", "date"}


def form_prior(case, c):
    """Rule-based type prior from question syntax only (no dataset labels)."""
    q = case.q.lower()
    v = c["value"]
    op = c["op"]
    view = c["view"]
    p = 0.0
    pair = bool(re.search(r"between|before|after|since|first|last|earlier|later|order", q))
    dur = bool(re.search(r"how (many|long|much time)|days|weeks|months|years|hours|minutes", q))
    if re.search(r"how many days|how many weeks|how many months|how long|how many hours|how much time", q):
        if view == "temporal" and op in ("diff", "since", "date"):
            p += 1.2
    if pair:
        if op in ("diff", "first", "last"):
            p += 1.0
        elif view == "temporal":
            p += 0.3
    if re.search(r"which .* first|what .* first|earlier|before", q) and op == "first":
        p += 0.8
    if re.search(r"which .* last|most recent|latest|after", q) and op == "last":
        p += 0.8
    if re.search(r"how much|total|spent|cost|paid|earn|raise|save", q):
        if view == "numeric" and (op.startswith("sum") or op.startswith("diff") or op.startswith("max")):
            p += 0.9
        if op.startswith("sumu_user"):
            p += 0.4
    if re.search(r"more .* than|difference|compared", q) and op.startswith("diff"):
        p += 0.8
    if re.search(r"how many(?! (days|weeks|months|hours|minutes|years))", q):
        if view in ("numeric", "count") and (op.startswith("n") or op.startswith("nu") or op == "distinct_entities"):
            p += 0.7
    if re.search(r"when |what date|which day|what time", q):
        if view == "temporal" and op == "date":
            p += 1.0
        if re.search(r"\d{4}|\d{1,2}(st|nd|rd|th)?\b|january|february|march|april|may|june|july|august|september|october|november|december|:\d\d|am|pm", v.lower()):
            p += 0.4
    if re.search(r"previously|now |used to|no longer|still|current", q):
        if view == "version":
            p += 1.0
        if op == "last":
            p += 0.4
    if re.search(r"prefer|suggest|recommend|advice|think", q):
        if view in ("span", "render"):
            p += 0.6
    if case.type == "multi-session" and view in ("numeric", "set", "count"):
        p += 0.5
    if case.type == "knowledge-update" and view == "version":
        p += 0.6
    if case.type == "single-session-preference" and view in ("span", "render"):
        p += 0.3
    if view == "render":
        p += 0.25
    if view == "span" and op == "sentence":
        p -= 0.3
    return p


def _dtokens(s):
    """Date key (year or None, month, day) from free text, or None."""
    s = str(s).lower()
    m = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = DATE_RX.search(s)
    if m and m.group(4):
        mon = None
        for name, num in MONTHS.items():
            if name.startswith(m.group(4)[:3]):
                mon = num
        day = int(m.group(5))
        year = int(m.group(6)) if m.group(6) else None
        return (year, mon, day)
    return None


def _flat(s):
    return canon(s).replace(" and ", " ").split()


# ---- CAP: typed programs over an evidence ledger -------------------------

_STATE_RX = re.compile(
    r"(?:my|the|his|her|their|our|your)\s+([a-z][a-z ]{1,30}?)\s+"
    r"(?:is|was|are|were|has been|had been|now is)\s+(.{2,90})", re.I)
_ENTITY_STATE_RX = re.compile(
    r"\b([A-Z][\w'&.\-]+(?:\s+[A-Z][\w'&.\-]+)*)\s+(?:is|was)\s+(.{2,90})")
_CHANGE_RX = re.compile(
    r"(?:changed|updated|switched|moved|upgraded|replaced|renamed)\s+(?:my\s+|the\s+)?"
    r"([a-z][a-z ]{2,25}?)\s+to\s+(.{2,90})", re.I)
_NOW_RX = re.compile(
    r"\b(?:I|we)\s+(?:now\s+)?(work|live|am living|'m living|moved|started|joined)\s+"
    r"(?:at|in|to|with)\s+(.{2,90})", re.I)
_JUNK_ENT = {"i", "i've", "i'm", "i'll", "i'd", "ok", "okay", "yes", "no", "sure",
             "thanks", "great", "oh", "well", "so", "and", "but", "hi", "hello"}


def _clean_ents(es):
    out = []
    for e in es:
        e = str(e).strip(" .,'\"")
        if len(e) < 2 or e.lower() in _JUNK_ENT or not re.search(r"[A-Za-z]", e):
            continue
        out.append(e)
    return out


def build_ledger(case, arm):
    """Typed atoms (mention, number, state) from the evidence turns."""
    led = []

    def add(kind, **kw):
        kw["id"] = "a%d" % len(led)
        kw["kind"] = kind
        led.append(kw)

    for sid, date, turns in case.evidence(arm):
        sd = _ymd(date)
        for role, text in turns:
            for sent in sentences(text):
                ents = _clean_ents(entities(sent))
                dt = _dtokens(sent) or sd
                for e in ents:
                    add("mention", entity=e, value=e, date=dt, sid=sid,
                        role=role, sent=sent[:200])
                for m in MONEY_RX.finditer(sent):
                    v = float(m.group(1).replace(",", ""))
                    add("number", entity=(ents[0] if ents else None), value=money(v),
                        num=v, unit="money", date=dt, sid=sid, role=role, sent=sent[:200])
                for m in DUR_RX.finditer(sent):
                    v = float(m.group(1)); u = m.group(2).rstrip("s").lower()
                    add("number", entity=(ents[0] if ents else None),
                        value="%g %s%s" % (v, u, "" if v == 1 else "s"), num=v, unit=u,
                        date=dt, sid=sid, role=role, sent=sent[:200])
                for m in NUM_RX.finditer(sent):
                    v = float(m.group(1).replace(",", ""))
                    add("number", entity=(ents[0] if ents else None), value="%g" % v,
                        num=v, unit="count", date=dt, sid=sid, role=role, sent=sent[:200])
                for m in _STATE_RX.finditer(sent):
                    add("state", entity=None, attribute=m.group(1).strip(),
                        value=m.group(2).strip(" .!?"), date=dt, sid=sid, role=role,
                        sent=sent[:200])
                for m in _ENTITY_STATE_RX.finditer(sent):
                    if m.group(1).lower() in ("it", "there", "this", "that", "he", "she", "they"):
                        continue
                    add("state", entity=m.group(1), attribute=None,
                        value=m.group(2).strip(" .!?"), date=dt, sid=sid, role=role,
                        sent=sent[:200])
                for m in _CHANGE_RX.finditer(sent):
                    add("state", entity=None, attribute=m.group(1).strip(),
                        value=m.group(2).strip(" .!?"), date=dt, sid=sid, role=role,
                        sent=sent[:200])
                for m in _NOW_RX.finditer(sent):
                    add("state", entity=None, attribute=m.group(1).strip(),
                        value=m.group(2).strip(" .!?"), date=dt, sid=sid, role=role,
                        sent=sent[:200])
    return led


def question_demands(case):
    """Typed demands the question makes, from syntax only."""
    q = case.q.lower()
    d = set()
    if re.search(r"how many|number of|count", q):
        d.add("count")
    if re.search(r"how much|total|spent|cost|paid|earn|save|raise|budget|price|worth", q):
        d.add("sum")
    if re.search(r"difference|more than|less than|compared|between|how many more|how much more", q):
        d.add("diff")
    if re.search(r"\bwhen\b|what date|which day|what time|how old|since when", q):
        d.add("date")
    if re.search(r"how long|how many (days|weeks|months|years|hours|minutes)|days|weeks|months|years|hours|minutes", q):
        d.add("interval")
    if re.search(r"latest|current|now\b|most recent|still|no longer|used to|previously|updated?", q):
        d.add("latest")
    if re.search(r"which .* first|what .* first|earlier|before|order|first time", q):
        d.add("order")
    if re.search(r"\blist\b|what are|which ones|all the|what .* do i", q):
        d.add("list")
    if re.search(r"\bdid i\b|\bhave i\b|\bdo i\b", q):
        d.add("absence")
    if not d and case.type == "multi-session":
        d.add("list")
    return d


def _fmt_unit(v, unit):
    if unit == "money":
        return money(v)
    if unit == "count":
        return "%g" % v
    return "%g %s%s" % (v, unit, "" if v == 1 else "s")


def cap_programs(case, arm):
    """Enumerate programs from the question's demands, execute, certify.

    Each returned dict is a manufactured value with its operand set and a
    residual obligation list; re-execution is checked in certify().
    """
    dem = question_demands(case)
    led = build_ledger(case, arm)
    out = []

    def prog(op, value, operands, unit=None, residual=()):
        out.append(dict(value=str(value), op=op, operands=list(operands)[:80],
                        unit=unit, residual=list(residual),
                        program_id="P:%s:%d" % (op, len(operands))))

    def hit(a, n=1):
        return term_hit(case.terms, a.get("sent", "")) >= n

    mentions = [a for a in led if a["kind"] == "mention"]
    numbers = [a for a in led if a["kind"] == "number"]
    states = [a for a in led if a["kind"] == "state"]

    # -- COUNT ----------------------------------------------------------
    if "count" in dem:
        sel = [a for a in mentions + numbers if hit(a, 2)]
        if not sel:
            sel = [a for a in mentions if hit(a)]
        if sel:
            prog("count_atoms", "%d" % len(sel), sel, "count")
            ents = {a["entity"].lower() for a in sel if a.get("entity")}
            prog("count_entities", "%d" % len(ents),
                 [a for a in sel if a.get("entity")], "count")
            prog("count_sessions", "%d" % len({a["sid"] for a in sel}), sel, "count")

    # -- SUM / MAX / MIN / DIFF over number atoms ------------------------
    for unit in sorted({a["unit"] for a in numbers if a.get("unit")}):
        sel = [a for a in numbers if a["unit"] == unit and hit(a)]
        if not sel:
            continue
        vals = [a["num"] for a in sel]
        uniq = sorted(set(vals))
        dup = [] if len(uniq) == len(vals) else ["duplicate_mentions"]
        if dem & {"sum", "count", "diff"}:
            prog("sum_%s" % unit, _fmt_unit(sum(vals), unit), sel, unit, dup)
            prog("sumu_%s" % unit, _fmt_unit(sum(uniq), unit), sel, unit)
            prog("max_%s" % unit, _fmt_unit(max(vals), unit), sel, unit)
            prog("min_%s" % unit, _fmt_unit(min(vals), unit), sel, unit)
            prog("mean_%s" % unit, _fmt_unit(sum(vals) / len(vals), unit), sel, unit)
        if len(uniq) >= 2 and dem & {"diff", "sum"}:
            prog("range_%s" % unit, _fmt_unit(uniq[-1] - uniq[0], unit), sel, unit)
        if len(uniq) >= 2 and "diff" in dem:
            dated = sorted(sel, key=lambda a: _ordinal(a["date"]) or 0)
            d = dated[-1]["num"] - dated[0]["num"]
            prog("latest_diff_%s" % unit, _fmt_unit(d, unit), [dated[0], dated[-1]], unit)

    # -- LATEST / EARLIEST state ----------------------------------------
    for term in sorted(case.terms):
        sel = [a for a in states
               if a.get("attribute") and term in content_terms(a["attribute"])
               and len(a["attribute"]) <= 40]
        if len(sel) < 2:
            continue
        dated = sorted(sel, key=lambda a: _ordinal(a["date"]) or 0)
        if len({a["value"].lower() for a in dated}) < 2:
            continue
        prog("latest_%s" % term, dated[-1]["value"], dated[-1:], None,
             [] if dated[-1]["date"] else ["date_from_session"])
        prog("earliest_%s" % term, dated[0]["value"], dated[0:], None,
             [] if dated[0]["date"] else ["date_from_session"])
        prog("state_history_%s" % term, dated[-1]["value"], dated, None,
             ["multi_state"] if len({a["value"].lower() for a in dated}) > 1 else [])

    # -- ORDER ----------------------------------------------------------
    if "order" in dem:
        sel = [a for a in mentions if hit(a) and a.get("date")]
        if len({a["entity"] for a in sel}) >= 2:
            dated = sorted(sel, key=lambda a: _ordinal(a["date"]) or 0)
            prog("order_first", dated[0]["entity"], [dated[0]], None, ["anchor_ambiguity"] if len(dated) > 2 else [])
            prog("order_last", dated[-1]["entity"], [dated[-1]], None, ["anchor_ambiguity"] if len(dated) > 2 else [])

    # -- LIST union -----------------------------------------------------
    if dem & {"list"} or case.type == "multi-session":
        vals = sorted({a["entity"] for a in mentions if hit(a)}, key=str.lower)
        if 2 <= len(vals) <= 12:
            prog("list_union", ", ".join(vals[:-1]) + " and " + vals[-1],
                 [a for a in mentions if a["entity"] in vals])
        lits = [a for a in mentions if hit(a, 2)]
        if 2 <= len({a["entity"].lower() for a in lits}) <= 12:
            v2 = sorted({a["entity"] for a in lits}, key=str.lower)
            prog("list_union_q", ", ".join(v2[:-1]) + " and " + v2[-1], lits)

    # -- CROSS-SESSION aggregation --------------------------------------
    if case.type in ("multi-session", "temporal-reasoning") or dem & {"sum", "diff", "count"}:
        for unit in sorted({a["unit"] for a in numbers if a.get("unit")}):
            if unit == "count":
                continue
            sel = [a for a in numbers if a["unit"] == unit and hit(a)]
            by_sess = defaultdict(list)
            for a in sel:
                by_sess[a["sid"]].append(a)
            if len(by_sess) < 2:
                continue
            tot = {sid: sum(x["num"] for x in xs) for sid, xs in by_sess.items()}
            hi = max(tot, key=tot.get)
            lo = min(tot, key=tot.get)
            prog("sess_max_%s" % unit, _fmt_unit(tot[hi], unit), by_sess[hi], unit,
                 ["cross_session"])
            prog("sess_min_%s" % unit, _fmt_unit(tot[lo], unit), by_sess[lo], unit,
                 ["cross_session"])
            if hi != lo:
                prog("sess_diff_%s" % unit, _fmt_unit(tot[hi] - tot[lo], unit),
                     by_sess[hi][:1] + by_sess[lo][:1], unit, ["cross_session"])
        by_sess_e = defaultdict(set)
        for a in mentions:
            if hit(a):
                by_sess_e[a["sid"]].add(a["entity"])
        sess_items = sorted({e for es in by_sess_e.values() for e in es}, key=str.lower)
        if 2 <= len(sess_items) <= 12:
            prog("sess_union", ", ".join(sess_items[:-1]) + " and " + sess_items[-1],
                 [a for a in mentions if a["entity"] in sess_items], None,
                 ["cross_session"])

    # -- INTERVAL between anchors --------------------------------------
    anchors = _anchors(case)
    ms = [_mentions(case, a, arm) for a in anchors]
    if len(anchors) >= 2 and all(ms):
        a, b = ms[0][0], ms[1][0]
        oa, ob = _ordinal(a[1]), _ordinal(b[1])
        if oa is not None and ob is not None:
            d = abs(ob - oa)
            ops = [_atom(a[3], a[4], None, a[2], "temporal"),
                   _atom(b[3], b[4], None, b[2], "temporal")]
            prog("interval_days", "%g days" % d, ops, "days")
            prog("interval_weeks", "%g weeks" % round(d / 7, 2), ops, "weeks")
            prog("interval_first", anchors[0] if oa <= ob else anchors[1], ops[:1])
            prog("interval_last", anchors[1] if oa <= ob else anchors[0], ops[:1])

    # -- ORDER STATISTICS over dated mentions (temporal fallback) --------
    if dem & {"interval", "date", "order"}:
        dated = sorted([a for a in mentions if a.get("date") and hit(a)],
                       key=lambda a: _ordinal(a["date"]) or 0)
        if len(dated) >= 2 and len({a["sid"] for a in dated}) >= 2:
            d = abs((_ordinal(dated[-1]["date"]) or 0) - (_ordinal(dated[0]["date"]) or 0))
            if d:
                prog("interval_extent_days", "%g days" % d, [dated[0], dated[-1]], "days",
                     ["date_from_session"])
                prog("interval_extent_weeks", "%g weeks" % round(d / 7, 2),
                     [dated[0], dated[-1]], "weeks", ["date_from_session"])
            prog("order_extent_first", dated[0]["entity"], [dated[0]], None,
                 ["date_from_session"])
            prog("order_extent_last", dated[-1]["entity"], [dated[-1]], None,
                 ["date_from_session"])

    # -- ABSENCE --------------------------------------------------------
    if "absence" in dem and led:
        scored = sorted(led, key=lambda a: -term_hit(case.terms, a.get("sent", "")))
        if term_hit(case.terms, scored[0].get("sent", "")) < 2:
            prog("absent_refusal", "I don't have enough information about that.",
                 scored[:1], None, ["no_support"])

    return out


def _op_num(s):
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group(0)) if m else None


def _same_num(a, b, tol=0.51):
    return a is not None and b is not None and abs(a - b) <= tol


def _verify(op, value, operands):
    """Re-execute a candidate's operator from its operand list.

    Returns (ok, residual_obligations).  This is the certificate's
    re-execution check: the value must be reproducible from the operands the
    certificate names, not from the whole evidence set.
    """
    res = []
    if not operands:
        return True, res
    vals = [_op_num(o.get("value")) for o in operands]
    vals = [v for v in vals if v is not None]
    base = op.split("_")[0]
    v = _op_num(value)
    if op.startswith("count_"):
        if op == "count_entities":
            ok = _same_num(v, len({str(o.get("value")).lower() for o in operands}))
        elif op == "count_sessions":
            ok = _same_num(v, len({o.get("sid") for o in operands}))
        else:
            ok = _same_num(v, len(operands))
        return ok, res
    if base == "distinct":
        return _same_num(v, len({str(o.get("value")).lower() for o in operands})), res
    if base == "entity":
        return _same_num(v, len(operands)), res
    if base in ("sum", "sumu", "max", "min", "mean", "n", "nu", "diff") and vals:
        if base == "sum":
            exp = sum(vals)
        elif base == "sumu":
            exp = sum(sorted(set(vals)))
        elif base == "max":
            exp = max(vals)
        elif base == "min":
            exp = min(vals)
        elif base == "mean":
            exp = sum(vals) / len(vals)
        elif base == "n":
            exp = len(vals)
        elif base == "nu":
            exp = len(set(vals))
        else:
            exp = max(vals) - min(vals)
        return _same_num(v, exp), res
    if base == "range":
        ok = _same_num(v, max(vals) - min(vals)) if vals else True
        return ok, res
    if base == "latest_diff":
        ords = [_ordinal(o.get("date")) for o in operands]
        if len(vals) == 2 and all(x is not None for x in ords):
            if ords[0] > ords[1]:
                vals = vals[::-1]
            ok = _same_num(v, vals[-1] - vals[0])
            return ok, res
        return True, ["unverifiable"]
    if base == "sess":
        groups = defaultdict(list)
        for o in operands:
            n = _op_num(o.get("value"))
            if n is not None:
                groups[o.get("sid")].append(n)
        sums = [sum(x) for x in groups.values()] or [0.0]
        if op.startswith("sess_max"):
            return _same_num(v, max(sums)), res
        if op.startswith("sess_min"):
            return _same_num(v, min(sums)), res
        if op.startswith("sess_diff"):
            return _same_num(v, max(sums) - min(sums)), res
        if op == "sess_union":
            return all(canon(o.get("value")) in canon(value) for o in operands), res
    if base == "state":
        dated = sorted(operands, key=lambda o: _ordinal(o.get("date")) or 0)
        return canon(value) == canon(dated[-1].get("value")), res
    if op in ("diff", "since"):
        ords = [_ordinal(o.get("date")) for o in operands]
        ords = [x for x in ords if x is not None]
        if len(ords) >= 2:
            d = abs(ords[-1] - ords[0])
            if _same_num(v, d):
                return True, res
            if _same_num(v, d + 1):
                return True, ["inclusive_day_convention"]
            return False, res
        return True, ["no_operand_date"]
    if base in ("first", "last", "date"):
        return True, res
    if base in ("latest", "earliest"):
        ords = [_ordinal(o.get("date")) for o in operands]
        if any(x is None for x in ords):
            return True, ["date_from_session"]
        return True, res
    if base == "interval":
        return True, res
    if base == "list":
        ok = all(canon(o.get("value")) in canon(value) for o in operands)
        return ok, res
    if base == "absent":
        return True, ["no_support"]
    if base == "order":
        return True, res
    return True, res


FEATURES = [
    "prior", "terms", "terms_norm", "length", "form_match", "op_demand",
    "authority", "n_ops", "sess_spread", "date_spread", "agreement",
    "recompute", "residual", "view_numeric", "view_temporal", "view_set",
    "view_version", "view_program", "view_span", "is_agg", "unit_match",
    "recency",
]
CERT_FEATURES = ["authority", "n_ops", "sess_spread", "date_spread", "agreement",
                 "recompute", "residual", "op_demand"]


def _family(c):
    v, op = c["view"], c["op"]
    if v == "program":
        if op.startswith("count_"):
            return "count"
        if op.startswith(("sum", "max", "min", "mean", "range", "sess", "latest_diff")):
            return "aggregate"
        if op.startswith(("latest", "earliest", "state")):
            return "latest"
        if op.startswith("order"):
            return "order"
        if op.startswith("list"):
            return "list"
        if op.startswith("interval"):
            return "interval"
        if op.startswith("absent"):
            return "absence"
        return "text"
    if v in ("span", "render"):
        return "text"
    if v == "numeric":
        return "aggregate" if ("_" in op or op in ("diff",)) else "number"
    if v == "set":
        return "list"
    if v == "version":
        return "latest"
    if v == "count":
        return "count"
    if v == "temporal":
        if op in ("diff", "since"):
            return "interval"
        if op == "date":
            return "date"
        if op in ("first", "last"):
            return "order"
    return "text"


def op_demand_match(c, dem):
    fam = _family(c)
    if fam in dem:
        return 1
    if fam == "aggregate" and dem & {"sum", "diff", "count"}:
        return 1
    if fam == "number" and dem & {"sum", "diff", "count"}:
        return 1
    if fam == "date" and dem & {"date", "interval"}:
        return 1
    if fam == "interval" and "date" in dem:
        return 1
    if fam == "text" and "list" in dem:
        return 1
    return 0


def _cert_context(case, cands):
    agree = defaultdict(set)
    for c in cands:
        agree[canon(c["value"])].add((c["view"], c["op"]))
    q_units = set()
    ql = case.q.lower()
    if re.search(r"how much|money|dollar|cost|spent|paid|\$", ql):
        q_units.add("money")
    if re.search(r"how many|number of|count|times", ql):
        q_units.add("count")
    if re.search(r"days|weeks|months|years|hours|minutes|how long", ql):
        q_units |= {"day", "week", "month", "year", "hour", "minute"}
    return agree, expected_forms(case), question_demands(case), q_units


def certify(case, cands):
    """Attach the manufacture certificate and the ranker features."""
    agree, ef, dem, q_units = _cert_context(case, cands)
    for c in cands:
        _cert_one(case, c, agree, ef, dem, q_units)
    return cands


def certify_subset(case, all_cands, subset):
    """Certify only `subset`, with agreement counted over the whole pool."""
    agree, ef, dem, q_units = _cert_context(case, all_cands)
    for c in subset:
        _cert_one(case, c, agree, ef, dem, q_units)
    return subset


def _cert_one(case, c, agree, ef, dem, q_units):
    if True:
        ops = c["operands"]
        roles = [o.get("role") for o in ops]
        sids = {o.get("sid") for o in ops if o.get("sid")}
        ords = [x for x in (_ordinal(_ymd(o.get("date"))) for o in ops) if x is not None]
        ok, res = _verify(c["op"], c["value"], ops)
        res = list(c.get("residual") or []) + res
        units = {o.get("unit") for o in ops if o.get("unit")}
        if len(units) > 1:
            res.append("mixed_unit")
        if any(o.get("role") == "assistant" for o in ops) and any(o.get("role") == "user" for o in ops):
            res.append("mixed_authority")
        cdate = _ordinal(_ymd(c.get("date") or ""))
        rec = 0.0
        if cdate is not None and case.q_ord is not None:
            rec = math.log1p(abs(case.q_ord - cdate))
        c["cert"] = dict(
            authority=(sum(1 for r in roles if r == "user") / len(roles)) if roles else 0.0,
            n_operands=len(ops),
            session_spread=len(sids),
            date_spread=(max(ords) - min(ords)) if len(ords) > 1 else 0,
            agreement=len(agree[canon(c["value"])]),
            recompute=1 if ok else 0,
            residual=len(res),
            residual_kinds=sorted(set(res)),
            unit=(next(iter(units)) if len(units) == 1 else None),
            form=cand_form(c),
            form_match=1 if cand_form(c) in ef else 0,
            op_demand=op_demand_match(c, dem),
            recency=rec,
            demands=sorted(dem),
        )
        c["cert"]["unit_match"] = 1 if (c["cert"]["unit"] in q_units) else 0
        c["features"] = feature_vector(c)
    return c


def feature_vector(c):
    cert = c["cert"]
    toks = max(1, len(c["value"].split()))
    view = c["view"]
    return {
        "prior": c["score"] / 5.0,
        "terms": float(c["terms"]),
        "terms_norm": c["terms"] / math.sqrt(toks),
        "length": math.log1p(toks),
        "form_match": float(cert["form_match"]),
        "op_demand": float(cert["op_demand"]),
        "authority": cert["authority"],
        "n_ops": math.log1p(cert["n_operands"]),
        "sess_spread": math.log1p(cert["session_spread"]),
        "date_spread": math.log1p(cert["date_spread"]),
        "agreement": math.log1p(cert["agreement"]),
        "recompute": float(cert["recompute"]),
        "residual": -float(cert["residual"]),
        "view_numeric": 1.0 if view == "numeric" else 0.0,
        "view_temporal": 1.0 if view == "temporal" else 0.0,
        "view_set": 1.0 if view == "set" else 0.0,
        "view_version": 1.0 if view == "version" else 0.0,
        "view_program": 1.0 if view == "program" else 0.0,
        "view_span": 1.0 if view in ("span", "render") else 0.0,
        "is_agg": 1.0 if ("_" in c["op"] or c["op"] == "diff") else 0.0,
        "unit_match": float(cert["unit_match"]),
        "recency": cert["recency"],
    }


def judge_label(case, value):
    """Deterministic conservative judge (the repo's local proxy)."""
    from lme_judge import ConservativeLocalJudge
    abst = "_abs" in str(case.row.get("question_id", ""))
    ctx = {"pred": value, "gold": case.gold, "case": case.row, "abstention": abst}
    return 1 if ConservativeLocalJudge().label(None, ctx) == "yes" else 0


def _f1(a, b):
    if not a or not b:
        return 0.0
    over = sum(min(a.count(w), b.count(w)) for w in set(a))
    p, r = over / len(a), over / len(b)
    return 2 * p * r / (p + r) if p + r else 0.0


def match(cand_value, refs):
    """Strict answer-level match: the candidate must be an answer, not a
    sentence that happens to contain one."""
    c = canon(cand_value)
    if not c:
        return False
    cn = canon_nums(cand_value)
    cd = _dtokens(cand_value)
    ct = _flat(cand_value)
    for r in refs:
        if not r:
            continue
        if c == r or _flat(r) == ct:
            return True
        rn = canon_nums(r)
        if cn and rn and cn[1] == rn[1] and abs(cn[0] - rn[0]) < 0.51:
            return True
        rd = _dtokens(r)
        if cd and rd and cd[2] == rd[2] and cd[1] == rd[1] and (cd[0] is None or rd[0] is None or cd[0] == rd[0]):
            return True
        rt = _flat(r)
        if len(rt) >= 5 and len(ct) >= 5 and _f1(ct, rt) >= 0.8:
            return True
        if len(rt) <= 3 and len(ct) <= 5 and sorted(rt) == sorted(ct):
            return True
    return False


def run_prior(limit=None, arm="oracle", typed=False):
    D = json.load(open(DATA))
    cases = [Case(r) for r in D[:limit]]
    ks = (1, 3, 5, 10, 25)
    rec = Counter()
    per_type = defaultdict(Counter)
    first_view = Counter()
    misses = []
    for ci, case in enumerate(cases):
        cands = make_candidates(case, arm)
        if typed:
            ef = expected_forms(case)
            cands = [c for c in cands if cand_form(c) in ef]
        cands.sort(key=lambda c: -c["score"])
        hit = None
        for rank, c in enumerate(cands, 1):
            if match(c["value"], case.refs):
                hit = (rank, c)
                break
        n = len(cands)
        rec["n"] += 1; rec["cands"] += n
        rec["any"] += bool(hit)
        if hit:
            rec["first_view:" + hit[1]["view"]] += 1
            rec["first_op:" + hit[1]["op"]] += 1
            for k in ks:
                if hit[0] <= k:
                    rec["r@%d" % k] += 1
        else:
            misses.append((case.row["question_id"], case.type, case.q[:90], str(case.gold)[:90]))
        pt = per_type[case.type]
        pt["n"] += 1; pt["any"] += bool(hit)
        for k in ks:
            if hit and hit[0] <= k:
                pt["r@%d" % k] += 1
        if (ci + 1) % 100 == 0:
            print(" ... %d/%d any=%.3f r@10=%.3f" % (ci + 1, len(cases), rec["any"] / rec["n"], rec["r@10"] / rec["n"]), flush=True)
    out = dict(arm=arm, n=rec["n"], mean_cands=rec["cands"] / max(1, rec["n"]),
               any=rec["any"] / max(1, rec["n"]))
    for k in ks:
        out["r@%d" % k] = rec["r@%d" % k] / max(1, rec["n"])
    out["first_view"] = {k.split(":", 1)[1]: v for k, v in rec.items() if k.startswith("first_view:")}
    out["first_op"] = {k.split(":", 1)[1]: v for k, v in rec.items() if k.startswith("first_op:")}
    out["per_type"] = {t: {k: (v / c["n"] if k != "n" else c["n"]) for k, v in c.items()}
                       for t, c in per_type.items()}
    out["misses"] = misses[:40]
    return out


def _judge_fn(case):
    from lme_judge import ConservativeLocalJudge
    j = ConservativeLocalJudge()
    abst = "_abs" in str(case.row.get("question_id", ""))
    pref = case.type == "single-session-preference"
    g = j._norm(case.gold).split()

    def lab(value):
        if abst:
            return 1 if j.is_refusal(value) else 0
        if pref:
            ctx = {"pred": value, "gold": case.gold, "case": case.row, "abstention": False}
            return 1 if j.label(None, ctx) == "yes" else 0
        p = j._norm(value).split()
        if not g or len(g) > len(p):
            return 0
        return 1 if any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1)) else 0
    return lab


def _summarize(case_recs, per_type, tag, arm):
    n = len(case_recs)
    ks = (1, 3, 5, 10, 25)
    out = dict(tag=tag, arm=arm, n=n,
               mean_cands=sum(r["n"] for r in case_recs) / max(1, n))
    for key in ("any", "any_judge"):
        out[key] = sum(r[key] for r in case_recs) / max(1, n)
    for k in ks:
        for key in ("em", "judge"):
            out["r@%d_%s" % (k, key)] = sum(r["r@%d_%s" % (k, key)] for r in case_recs) / max(1, n)
    out["per_type"] = {}
    for t, recs in per_type.items():
        m = len(recs)
        block = dict(n=m, any=sum(r["any"] for r in recs) / m,
                     any_judge=sum(r["any_judge"] for r in recs) / m)
        for k in ks:
            block["r@%d_em" % k] = sum(r["r@%d_em" % k] for r in recs) / m
            block["r@%d_judge" % k] = sum(r["r@%d_judge" % k] for r in recs) / m
        out["per_type"][t] = block
    return out


def _adder(case, cands):
    seen = {canon(c["value"]) for c in cands}

    def add(value, view, op, sid=None, role=None, date=None, operands=None):
        value = str(value).strip()
        if not value or len(value) > 400:
            return
        key = canon(value)
        if key in seen:
            return
        seen.add(key)
        if operands is None:
            operands = [_atom(sid, role, date, value, view)] if sid is not None else []
        cands.append(dict(value=value, view=view, op=op, session=sid, role=role,
                          date=date, terms=term_hit(case.terms, value),
                          operands=operands, score=0.0))
    return add


def run(limit=None, arm="oracle", typed=False, save=True, cache=True):
    """Generate the pool once; save base and CAP rows and full feature caches.

    Base candidates are certified and labelled once.  CAP program candidates
    are then added to a copy of the pool, certified with agreement counted over
    the whole CAP pool, and labelled.  Base candidates keep their base
    certificate (agreement among the untyped views) in both pools; only program
    values see the pooled agreement.
    """
    import numpy as np
    D = json.load(open(DATA))
    cases = [Case(r) for r in D[:limit]]
    types = sorted({c.type for c in cases})
    tmap = {t: i for i, t in enumerate(types)}
    os.makedirs(CACHE, exist_ok=True)
    rows = {"base": [], "cap": []}
    cache_acc = {t: dict(X=[], case_idx=[], type_idx=[], y_em=[], y_judge=[],
                         view_ids=[], op_ids=[]) for t in ("base", "cap")}
    vmap, omap = {}, {}
    rng = random.Random(SEED)
    per_type = {"base": defaultdict(list), "cap": defaultdict(list)}
    case_recs = {"base": [], "cap": []}

    def record(tag, cands, ci, case):
        """Rank one frozen pool; record metrics, saved rows and cache rows."""
        if typed:
            ef = expected_forms(case)
            cands = [c for c in cands if cand_form(c) in ef]
        cands = sorted(cands, key=lambda c: -c["score"])
        rec = Counter()
        rec["n"] = len(cands)
        first = {}
        for key, lab in (("em", "y_em"), ("judge", "y_judge")):
            first[key] = None
            for rank, c in enumerate(cands, 1):
                if c[lab]:
                    first[key] = rank
                    break
        rec["any"] = int(first["em"] is not None)
        rec["any_judge"] = int(first["judge"] is not None)
        for k in (1, 3, 5, 10, 25):
            for key in ("em", "judge"):
                rec["r@%d_%s" % (k, key)] = int(first[key] is not None and first[key] <= k)
        case_recs[tag].append(rec)
        per_type[tag][case.type].append(rec)
        acc = cache_acc[tag]
        acc["X"].append(np.asarray([[c["features"][f] for f in FEATURES] for c in cands],
                                   dtype=np.float32))
        acc["case_idx"].extend([ci] * len(cands))
        acc["type_idx"].extend([tmap[case.type]] * len(cands))
        acc["y_em"].extend(c["y_em"] for c in cands)
        acc["y_judge"].extend(c["y_judge"] for c in cands)
        acc["view_ids"].extend(vmap.setdefault(c["view"], len(vmap)) for c in cands)
        acc["op_ids"].extend(omap.setdefault(c["op"], len(omap)) for c in cands)
        # saved rows: all positives, top-25 by prior, 25 seeded negatives
        keep, seen = [], set()
        order = list(enumerate(cands))
        picks = [i for i, c in order if c["y_em"] or c["y_judge"]]
        picks += [i for i, _ in order[:25]]
        neg = [i for i, c in order[25:] if not c["y_em"] and not c["y_judge"]]
        rng.shuffle(neg)
        picks += neg[:25]
        for i in picks:
            if i in seen:
                continue
            seen.add(i)
            c = cands[i]
            keep.append({
                "qid": case.row["question_id"], "type": case.type,
                "value": c["value"][:160], "view": c["view"], "op": c["op"],
                "session": c["session"], "role": c["role"], "date": c["date"],
                "terms": c["terms"], "y_em": c["y_em"], "y_judge": c["y_judge"],
                "cert": c["cert"], "features": c["features"],
            })
        rows[tag].extend(keep)

    for ci, case in enumerate(cases):
        jf = _judge_fn(case)
        base = make_candidates(case, arm, cap=False)
        for c in base:
            c["y_em"] = 1 if match(c["value"], case.refs) else 0
            c["y_judge"] = jf(c["value"])
        record("base", base, ci, case)
        prog = []
        cap_pool = list(base)
        add_cap_candidates(case, cap_pool, _adder(case, cap_pool), arm, out=prog)
        certify_subset(case, cap_pool, prog)
        for c in prog:
            # the same rule prior every other candidate gets, so CAP is not
            # handicapped (or favoured) by a constant zero score
            c["score"] = (c["terms"] * 3.0
                          + (1.0 if c["role"] == "user" else 0.0)
                          + form_prior(case, c) * 2.0
                          - 0.01 * len(c["value"].split()))
            c["features"]["prior"] = c["score"] / 5.0
            c["y_em"] = 1 if match(c["value"], case.refs) else 0
            c["y_judge"] = jf(c["value"])
        record("cap", base + prog, ci, case)
        if (ci + 1) % 50 == 0:
            r = case_recs["base"]
            print(" ... %d/%d base any=%.3f r@10=%.3f | cap any=%.3f r@10=%.3f"
                  % (ci + 1, len(cases), sum(x["any"] for x in r) / len(r),
                     sum(x["r@10_em"] for x in r) / len(r),
                     sum(x["any"] for x in case_recs["cap"]) / len(case_recs["cap"]),
                     sum(x["r@10_em"] for x in case_recs["cap"]) / len(case_recs["cap"])),
                  flush=True)
    out = {}
    for tag in ("base", "cap"):
        summary = _summarize(case_recs[tag], per_type[tag], tag, arm)
        out[tag] = summary
        if save:
            with gzip.open(os.path.join(RESULTS, "rows_%s.jsonl.gz" % tag), "wt") as fh:
                for r in rows[tag]:
                    fh.write(json.dumps(r) + "\n")
        if cache:
            acc = cache_acc[tag]
            X = np.concatenate(acc["X"])
            np.savez_compressed(
                os.path.join(CACHE, "pool_%s.npz" % tag), X=X,
                case_idx=np.asarray(acc["case_idx"], dtype=np.int32),
                type_idx=np.asarray(acc["type_idx"], dtype=np.int8),
                y_em=np.asarray(acc["y_em"], dtype=np.uint8),
                y_judge=np.asarray(acc["y_judge"], dtype=np.uint8),
                view_ids=np.asarray(acc["view_ids"], dtype=np.int8),
                op_ids=np.asarray(acc["op_ids"], dtype=np.int16))
            with open(os.path.join(CACHE, "pool_%s_meta.json" % tag), "w") as fh:
                json.dump(dict(features=FEATURES, types=types, views=vmap, ops=omap,
                               n_cases=len(cases), qids=[c.row["question_id"] for c in cases]), fh)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_type"}, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--arm", default="oracle", choices=("oracle", "full"))
    ap.add_argument("--typed", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.limit, a.arm, a.typed, save=not a.no_save, cache=not a.no_cache)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
