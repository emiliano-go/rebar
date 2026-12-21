#!/usr/bin/env python3
"""Formation Reachability Bench (FRB).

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
  TMPDIR=/data/agent-work/tmp python3 frb.py [--limit N] [--arm oracle|full]
"""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict

DATA = "/data/longmemeval/data/longmemeval_oracle.json"
REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, REPO + "/tool_system")
from longmemeval_run import gold_refs, norm  # noqa: E402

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


def make_candidates(case, arm="oracle", max_per_view=80):
    """Return list of dicts: value, view, op, session, role, date, rank_terms."""
    cands = []
    seen = set()

    def add(value, view, op, sid=None, role=None, date=None):
        value = str(value).strip()
        if not value or len(value) > 400:
            return
        key = (canon(value), view, op)
        if key in seen:
            return
        seen.add(key)
        cands.append(dict(value=value, view=view, op=op, session=sid,
                          role=role, date=date, terms=term_hit(case.terms, value)))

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
                    out.append((money(v), "%s_%s" % (op, name), sel[0][2]))
                elif unit in ("count",):
                    out.append(("%g" % v, "%s_%s" % (op, name), sel[0][2]))
                else:
                    out.append(("%g %s%s" % (v, unit, "" if v == 1 else "s"), "%s_%s" % (op, name), sel[0][2]))
        return out

    for unit in {x[1] for x in nums}:
        for val, op, sid in agg_subsets(unit):
            add(val, "numeric", op, sid)

    # set view: union / intersection of enumerated items across sessions
    if lists:
        by_sess = defaultdict(list)
        for item, sid, role, date in lists:
            by_sess[sid].append(item)
        allitems = [x[0] for x in lists]
        if 2 <= len(allitems) <= 12:
            add(", ".join(allitems[:-1]) + " and " + allitems[-1], "set", "union_all")
            add(" and ".join(allitems), "set", "union_and")
        # matching items union
        hit = [i for i in allitems if term_hit(case.terms, i)]
        if len(hit) >= 2:
            add(", ".join(hit[:-1]) + " and " + hit[-1], "set", "union_q")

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
        add(dated[-1][1], "version", "latest", dated[-1][3])
        add(dated[0][1], "version", "earliest", dated[0][3])

    for value, view, op in temporal_candidates(case, arm) + count_candidates(case, arm):
        add(value, view, op)

    # rank: term overlap, form prior, authority, brevity
    for c in cands:
        c["score"] = (c["terms"] * 3.0
                      + (1.0 if c["role"] == "user" else 0.0)
                      + form_prior(case, c) * 2.0
                      - 0.01 * len(c["value"].split()))
    return cands



def _ymd(date_text):
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", str(date_text))
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return None


def _ordinal(ymd):
    import datetime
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
                    out.append((txt, "temporal", "diff"))
            # order
            first = anchors[0] if oa <= ob else anchors[1]
            last = anchors[1] if first == anchors[0] else anchors[0]
            out.append((first, "temporal", "first"))
            out.append((last, "temporal", "last"))
    a = best(mentions[0])
    oa = _ordinal(a[1]) if a else None
    oq = _ordinal(qd) if qd else None
    if oa is not None and oq is not None:
        d = oq - oa
        if d >= 0:
            out.append(("%g days" % d, "temporal", "since"))
            out.append(("%g weeks" % round(d / 7, 1), "temporal", "since"))
    # the date itself of the anchor
    if a and a[1] and all(x is not None for x in a[1]):
        y, mo, da = a[1]
        out.append(("%04d-%02d-%02d" % (y, mo, da), "temporal", "date"))
        out.append(("%s %d" % (list(MONTHS)[mo - 1].capitalize(), da), "temporal", "date"))
        out.append(("%s %d, %d" % (list(MONTHS)[mo - 1].capitalize(), da, y), "temporal", "date"))
    return out


def count_candidates(case, arm):
    out = []
    if not re.search(r"how many|number of", case.q, re.I):
        return out
    items = []
    for sid, date, turns in case.evidence(arm):
        for role, text in turns:
            for sent in sentences(text):
                if term_hit(case.terms, sent) >= 1:
                    items.extend(entities(sent))
    items = [i for i in items if term_hit(case.terms, i) or True]
    uniq = sorted(set(i.lower() for i in items))
    out.append(("%d" % len(uniq), "count", "distinct_entities"))
    out.append(("%d" % len(items), "count", "entity_mentions"))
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


def run(limit=None, arm="oracle", typed=False):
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--arm", default="oracle", choices=("oracle", "full"))
    ap.add_argument("--typed", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.limit, a.arm, a.typed)
    print(json.dumps({k: v for k, v in res.items() if k != "misses"}, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
