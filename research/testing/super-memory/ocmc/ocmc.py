#!/usr/bin/env python3
"""Obligation-closure memory controller (OCMC) test harness.

Deterministic, CPU-only, no model calls.  A question is a set of typed
obligations arranged in an AND/OR tree.  Each obligation has a deterministic
check over the saved LongMemEval evidence documents, a cost and a certificate.
Allocation spends a check budget on leaves; closure accepts only when the tree
evaluates true with truthful leaves.  An open tree returns the frontier and an
act: expand, qualify or abstain.

The module is deliberately small: Certificate, Leaf, Corpus, checks, evaluate,
allocate, act, and the answer operators used by run.py.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- certificates


@dataclass
class Certificate:
    """What justifies a leaf status.

    pass    -> records that justify the demand
    fail    -> missing keys that justify the failure
    unknown -> audit interval that justifies the uncertainty
    """

    status: str  # pass | fail | unknown
    records: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    audit: list[str] = field(default_factory=list)
    reason: str = ""

    def truthful(self) -> bool:
        if self.status == "pass":
            return bool(self.records)
        if self.status == "fail":
            return bool(self.missing)
        return not self.records and not self.missing


@dataclass
class Leaf:
    id: str
    otype: str          # entity | attribute | time | aggregate | preference | absence | authority | admissibility | judge
    demand: str
    cost: int
    check: dict
    status: str = "unknown"
    cert: Certificate | None = None
    checked: bool = False
    value: float | None = None

    def resolve(self, corpus: "Corpus", question: str) -> None:
        self.status, self.cert = run_check(self.check, corpus, question)
        self.checked = True


# ---------------------------------------------------------------- corpus


@dataclass
class Match:
    doc: str
    line_no: int
    line: str
    span: tuple[int, int]
    date: str | None = None
    role: str = "none"


class Corpus:
    def __init__(self, docs: list[tuple[str, str]]):
        self.docs = docs
        self.lines: list[tuple[str, int, str, str]] = []
        self.doc_date: dict[str, str | None] = {}
        for doc, text in docs:
            d = None
            for line in text.splitlines():
                d = _date_of(line)
                if d:
                    break
            self.doc_date[doc] = d
            role = "none"
            for i, line in enumerate(text.splitlines(), 1):
                m = re.match(r"##\s+\d+\s+(User|Assistant)\b", line, re.I)
                if m:
                    role = m.group(1).lower()
                self.lines.append((doc, i, line, role))

    def find(self, pattern: str, flags: int = re.I, role: str | None = None) -> list[Match]:
        rx = re.compile(pattern, flags)
        out = []
        for doc, i, line, line_role in self.lines:
            if role and line_role != role:
                continue
            m = rx.search(line)
            if m:
                out.append(Match(doc, i, line.strip(), m.span(),
                                 _date_of(line) or self.doc_date.get(doc), line_role))
        return out

    def text(self) -> str:
        return "\n".join(line for _, _, line, _ in self.lines)


_DATE_RX = re.compile(
    r"(\d{4})[/-](\d{2})[/-](\d{2})|"
    r"(\d{4})/(\d{2})/(\d{2})|"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})",
    re.I,
)
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}


def _date_of(line: str) -> str | None:
    m = _DATE_RX.search(line)
    if not m:
        return None
    if m.group(1):
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if m.group(4):
        return f"{m.group(4)}-{m.group(5)}-{m.group(6)}"
    mon = _MONTHS[m.group(7).lower()]
    return f"{m.group(9)}-{mon:02d}-{int(m.group(8)):02d}"


_REL_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_REL_WEEKDAY = {d: i for i, d in enumerate(
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}


_WORD_NUM = {"a": 1, **{w: i for i, w in enumerate(
    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"], 1)}}


def resolve_dates(text: str, base: _dt.date | None) -> list[_dt.date]:
    """All dates a text mentions, explicit or relative to the session date."""
    out = []
    for m in _DATE_RX.finditer(text):
        d = _date_of(m.group(0))
        if d:
            out.append(d)
    if base is None:
        return out
    t = text.lower()
    for m in re.finditer(r"(\d+|" + "|".join(_WORD_NUM) + r")\s+(day|week|month|year)s?\s+ago", t):
        n = int(m.group(1)) if m.group(1).isdigit() else _WORD_NUM[m.group(1)]
        out.append(base - _dt.timedelta(days=n * _REL_DAYS[m.group(2)]))
    if "yesterday" in t:
        out.append(base - _dt.timedelta(days=1))
    for m in re.finditer(r"last\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", t):
        back = (base.weekday() - _REL_WEEKDAY[m.group(1)] - 1) % 7 + 1
        out.append(base - _dt.timedelta(days=back))
    for m in re.finditer(r"last\s+(week|month|year)", t):
        out.append(base - _dt.timedelta(days=_REL_DAYS[m.group(1)]))
    for m in re.finditer(r"mid[ -](january|february|march|april|may|june|july|august|september|october|november|december)", t):
        year = base.year if _MONTHS[m.group(1)] <= base.month else base.year - 1
        out.append(_dt.date(year, _MONTHS[m.group(1)], 15))
    for m in re.finditer(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?", t):
        mon, day = _MONTHS[m.group(1)], int(m.group(2))
        year = base.year if mon <= base.month else base.year - 1
        try:
            out.append(_dt.date(year, mon, day))
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})\b", t):
        try:
            out.append(_dt.date(base.year, int(m.group(1)), int(m.group(2))))
        except ValueError:
            pass
    return out


def resolve_date(text: str, base: _dt.date | None) -> _dt.date | None:
    ds = resolve_dates(text, base)
    return ds[0] if ds else None


def _parse_date(s: str | None) -> _dt.date | None:
    if not s:
        return None
    try:
        return _dt.date.fromisoformat(s)
    except ValueError:
        return None


def _num_value(tok: str) -> float | None:
    t = tok.lower()
    if t in _WORD_NUM:
        return float(_WORD_NUM[t])
    try:
        return float(t.replace(",", ""))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- checks


def run_check(check: dict, corpus: Corpus, question: str) -> tuple[str, Certificate]:
    op = check["op"]
    if op == "lookup":
        ms = corpus.find(check["pattern"])
        need = int(check.get("min_records", 1))
        if len(ms) >= need:
            return "pass", Certificate("pass", records=_recs(ms), reason=f"{len(ms)} record(s)")
        return "fail", Certificate("fail", missing=[f"no record matching {check['pattern']!r}"],
                                   reason="lookup empty")

    if op == "absence":
        ms = corpus.find(check["pattern"], role=check.get("role"))
        if not ms:
            return "pass", Certificate("pass", records=[{"doc": "*", "line_no": 0,
                                                         "text": "no matching record",
                                                         "span": [0, 0]}],
                                       reason="absence certified by full scan")
        return "fail", Certificate("fail", missing=[f"{len(ms)} record(s) match {check['pattern']!r}"],
                                   reason="evidence of presence")

    if op == "count":
        ms = corpus.find(check["pattern"])
        # count distinct documents, the unit the obligation speaks about
        n = len({m.doc for m in ms}) if check.get("unit", "doc") == "doc" else len(ms)
        want = int(check["eq"])
        if n == want:
            return "pass", Certificate("pass", records=_recs(ms), reason=f"count={n}")
        return "fail", Certificate("fail", missing=[f"count {n} != {want}"],
                                   reason=f"count={n}")

    if op == "interval":
        ms = corpus.find(check["pattern"])
        lo, hi = _parse_date(check.get("lo")), _parse_date(check.get("hi"))
        if not ms:
            return "fail", Certificate("fail", missing=["no dated record"], reason="interval empty")
        rx = re.compile(check["pattern"], re.I)
        dated = []
        for m in ms:
            base = _parse_date(m.date)
            if check.get("date_regex"):
                mm = re.search(check["date_regex"], m.line, re.I)
                ds = [resolve_date(mm.group(0), base)] if mm else []
            elif check.get("date_group"):
                mm = rx.search(m.line)
                ds = [resolve_date(mm.group(int(check["date_group"])), base)] if mm else []
            elif check.get("use_base"):
                ds = [base] if base else []
            else:
                ds = resolve_dates(m.line, base)
            for d in ds:
                if d:
                    dated.append((d, m))
        if not dated:
            return "unknown", Certificate("unknown", audit=["no parseable date in matched records"],
                                          reason="undated")
        good = [(d, m) for d, m in dated if (not lo or d >= lo) and (not hi or d <= hi)]
        if good:
            return "pass", Certificate("pass", records=_recs([m for _, m in good]),
                                       reason=f"dates {min(d for d,_ in good)}..{max(d for d,_ in good)}")
        return "fail", Certificate("fail", missing=[f"date {d} outside [{lo},{hi}]" for d, _ in dated],
                                   reason="date outside interval")

    if op == "aggregate":
        ms = corpus.find(check["filter"])
        rx = re.compile(check["number"], re.I)
        vals = []
        used = []
        for m in ms:
            line_vals = []
            for mm in rx.finditer(m.line):
                v = _num_value(mm.group(1))
                if v is not None:
                    line_vals.append(v)
                    used.append(m)
            if line_vals and "and a half" in m.line.lower():
                line_vals[-1] += 0.5
            vals.extend(line_vals)
        if not vals:
            return "fail", Certificate("fail", missing=["no numbers under filter"], reason="aggregate empty")
        got = {"sum": sum, "count": len, "max": max, "min": min}[check.get("agg", "sum")](vals)
        want = float(check["expected"])
        if abs(got - want) <= float(check.get("tol", 1e-6)):
            return "pass", Certificate("pass", records=_uniq(used), reason=f"{check.get('agg','sum')}={got:g}")
        return "fail", Certificate("fail", missing=[f"aggregate {got:g} != {want:g}"],
                                   reason=f"aggregate={got:g}")

    if op == "earlier":
        best = None
        for cand in ans["candidates"]:
            ms = corpus.find(cand["pattern"])
            ds = []
            for m in ms:
                base = _parse_date(m.date)
                if cand.get("date"):
                    mm = re.search(cand["date"], m.line, re.I)
                    found = [resolve_date(mm.group(1), base)] if mm else []
                else:
                    found = resolve_dates(m.line, base)
                ds.extend(d for d in found if d)
            if not ds:
                continue
            d = min(ds)
            if best is None or d < best[0]:
                best = (d, cand["label"])
        return best[1] if best else None
    if op == "value_of":
        for m in corpus.find(ans["pattern"]):
            mm = re.search(ans["value"], m.line, re.I)
            if mm:
                return mm.group(1)
        return None
    if op == "preference":
        rule = corpus.find(check["rule"])
        scope = [t for t in check.get("scope", []) if re.search(re.escape(t), question, re.I)]
        if rule and scope:
            return "pass", Certificate("pass", records=_recs(rule),
                                       reason=f"rule applies to scope {scope}")
        if not rule:
            return "fail", Certificate("fail", missing=["no stated preference rule"],
                                       reason="no rule")
        return "unknown", Certificate("unknown", audit=["preference rule found but scope unmatched"],
                                      reason="scope open")

    if op == "authority":
        ms = corpus.find(check["pattern"])
        if not ms:
            return "fail", Certificate("fail", missing=["no authoritative record"], reason="no record")
        dates = [d for d in (_parse_date(m.date) for m in ms) if d]
        if not dates:
            return "unknown", Certificate("unknown", audit=["authority record undated"], reason="undated")
        qd = _parse_date(check.get("as_of"))
        if qd and max(dates) > qd:
            return "fail", Certificate("fail", missing=[f"record {max(dates)} after as_of {qd}"],
                                       reason="future record")
        return "pass", Certificate("pass", records=_recs(ms), reason=f"authority {max(dates)}")

    if op == "admissible":
        ms = corpus.find(check["pattern"])
        if not ms:
            return "fail", Certificate("fail", missing=["no version record"], reason="no version")
        dated = [(m, _parse_date(m.date)) for m in ms]
        dated = [(m, d) for m, d in dated if d]
        if not dated:
            return "unknown", Certificate("unknown", audit=["versions undated"], reason="undated")
        latest, ld = max(dated, key=lambda x: x[1])
        rx = re.compile(check["value"], re.I)
        mm = rx.search(latest.line)
        if mm and mm.group(1) == check["expected"]:
            return "pass", Certificate("pass", records=_recs([latest]),
                                       reason=f"latest {ld} = {mm.group(1)}")
        got = mm.group(1) if mm else "?"
        return "fail", Certificate("fail", missing=[f"latest {ld} value {got} != {check['expected']}"],
                                    reason=f"superseded value {got}")

    if op == "delta":
        ds = []
        used = []
        for pat in check["patterns"]:
            ms = corpus.find(pat)
            per = []
            for m in ms:
                for d in resolve_dates(m.line, _parse_date(m.date)):
                    per.append(d)
                    used.append(m)
            if per:
                ds.append(min(per))
        if len(ds) < len(check["patterns"]):
            return "unknown", Certificate("unknown", audit=[f"dates {ds}"], reason="undated")
        got = abs((max(ds) - min(ds)).days)
        if got == int(check["eq"]):
            return "pass", Certificate("pass", records=_recs(used), reason=f"delta={got}d")
        return "fail", Certificate("fail", missing=[f"delta {got}d != {check['eq']}d"], reason=f"delta={got}d")

    if op == "judge_equiv":
        # expensive, uncertain: a semantic equivalence check approximated by a
        # high-recall regex over the best-scoring record.  Cost is paid in the
        # allocation; the certificate is the record plus an error region.
        ms = corpus.find(check["pattern"])
        if not ms:
            return "fail", Certificate("fail", missing=["no candidate record"], reason="no candidate")
        return "pass", Certificate("pass", records=_recs(ms[:1]),
                                    reason="judge-equivalence approximation, error region +-1 record")

    raise ValueError(f"unknown check op {op!r}")


def _recs(ms: list[Match]) -> list[dict]:
    return [{"doc": m.doc, "line_no": m.line_no, "text": m.line[:240],
             "span": list(m.span), "date": m.date} for m in ms]


def _uniq(ms: list[Match]) -> list[dict]:
    seen, out = set(), []
    for m in ms:
        key = (m.doc, m.line_no)
        if key not in seen:
            seen.add(key)
            out.append({"doc": m.doc, "line_no": m.line_no, "text": m.line[:240],
                        "span": list(m.span), "date": m.date})
    return out


# ---------------------------------------------------------------- closure


def node_children(node: dict) -> list:
    return node.get("children", [])


def evaluate(node: dict, leaves: dict[str, Leaf]) -> tuple[bool | None, list[str]]:
    """Three-valued AND/OR.  Returns (value, certificate leaf ids).

    Soundness: True is returned only when every justifying leaf is a truthful
    pass.  A checked leaf that fails is False, never True.
    """
    if "leaf" in node:
        leaf = leaves[node["leaf"]]
        if not leaf.checked:
            return None, []
        if leaf.status == "pass" and leaf.cert and leaf.cert.truthful():
            return True, [leaf.id]
        if leaf.status == "fail":
            return False, [leaf.id]
        return None, [leaf.id]
    op = node["op"]
    vals, certs = [], []
    for child in node_children(node):
        v, c = evaluate(child, leaves)
        vals.append(v)
        certs.extend(c)
    if op == "AND":
        if any(v is False for v in vals):
            return False, certs
        if all(v is True for v in vals):
            return True, certs
        return None, certs
    if op == "OR":
        if any(v is True for v in vals):
            return True, certs
        if all(v is False for v in vals):
            return False, certs
        return None, certs
    raise ValueError(f"unknown node op {op!r}")


@dataclass
class Closure:
    value: bool | None
    closed: bool
    cert_leaves: list[str]
    frontier: list[dict]
    act: str

    def as_dict(self) -> dict:
        return {"closed": self.closed, "value": self.value, "act": self.act,
                "cert_leaves": self.cert_leaves, "frontier": self.frontier}


def close(tree: dict, leaves: dict[str, Leaf], has_retrieval: bool = True) -> Closure:
    value, cert = evaluate(tree, leaves)
    frontier = []
    if value is None:
        for lid, leaf in leaves.items():
            if not leaf.checked:
                frontier.append({"id": lid, "type": leaf.otype, "demand": leaf.demand,
                                 "status": "unknown", "reason": "unchecked",
                                 "action": "expand" if leaf.check["op"] in
                                 ("lookup", "count", "interval", "aggregate", "absence", "authority", "admissible")
                                 else "qualify"})
            elif leaf.status == "unknown":
                frontier.append({"id": lid, "type": leaf.otype, "demand": leaf.demand,
                                 "status": "unknown", "reason": leaf.cert.reason if leaf.cert else "",
                                 "action": "qualify"})
    if value is True:
        act = "qualify" if any(leaves[c].otype == "judge" for c in cert) else "answer"
    elif value is False:
        act = "abstain"
    else:
        acts = {f["action"] for f in frontier}
        act = "expand" if "expand" in acts else ("qualify" if "qualify" in acts else "abstain")
    return Closure(value, value is True, cert, frontier, act)


def sound(tree: dict, leaves: dict[str, Leaf], corpus: Corpus, question: str) -> bool:
    """Exhaustively re-check every certificate leaf of a closed tree."""
    value, cert = evaluate(tree, leaves)
    if value is not True:
        return True
    for lid in cert:
        leaf = leaves[lid]
        status, c = run_check(leaf.check, corpus, question)
        if status != "pass" or not c.truthful():
            return False
    return True


# ---------------------------------------------------------------- allocation


def pass_prob(leaf: Leaf, priors: dict[str, float]) -> float:
    return priors.get(leaf.otype, 0.5)


def _node_stats(node: dict, leaves: dict[str, Leaf], checked: set[str],
                priors: dict[str, float]) -> tuple[float, float, float]:
    """(P true, P false, P unknown) for a node under independent leaves."""
    if "leaf" in node:
        lid = node["leaf"]
        leaf = leaves[lid]
        if lid in checked:
            if leaf.status == "pass":
                return 1.0, 0.0, 0.0
            if leaf.status == "fail":
                return 0.0, 1.0, 0.0
            # hypothetical check: the outcome is unknown until it runs
            p = pass_prob(leaf, priors)
            return p, 1.0 - p, 0.0
        return 0.0, 0.0, 1.0
    ps = [_node_stats(c, leaves, checked, priors) for c in node_children(node)]
    t = f = 1.0
    if node["op"] == "AND":
        for pt, _, _ in ps:
            t *= pt
        # P(AND false) = 1 - prod(P(child not false))
        notfalse = 1.0
        for pt, pf, pu in ps:
            notfalse *= (pt + pu)
        f = 1.0 - notfalse
        u = max(0.0, 1.0 - t - f)
        # normalize rounding
        s = t + f + u
        return t / s, f / s, u / s
    # OR
    for _, pf, _ in ps:
        f *= pf
    nottrue = 1.0
    for pt, pf, pu in ps:
        nottrue *= (pf + pu)
    t = 1.0 - nottrue
    u = max(0.0, 1.0 - t - f)
    s = t + f + u
    return t / s, f / s, u / s


def objective(tree: dict, leaves: dict[str, Leaf], checked: set[str],
              priors: dict[str, float]) -> float:
    """Expected decided obligation mass (all nodes, unknown discounted)."""

    def walk(node: dict) -> float:
        t, f, _ = _node_stats(node, leaves, checked, priors)
        here = t + f
        for c in node_children(node):
            here += walk(c)
        return here

    return walk(tree)


def allocate(tree: dict, leaves: dict[str, Leaf], budget: int,
             priors: dict[str, float], lam: float = 0.0) -> list[str]:
    """Greedy certified-gain-per-cost allocation with a Lagrangian stop."""
    checked: set[str] = set()
    spent = 0
    picks: list[str] = []
    while True:
        base = objective(tree, leaves, checked, priors)
        best, best_ratio = None, 0.0
        for lid, leaf in leaves.items():
            if lid in checked or spent + leaf.cost > budget:
                continue
            gain = objective(tree, leaves, checked | {lid}, priors) - base
            ratio = gain / leaf.cost
            if ratio > best_ratio + 1e-12:
                best, best_ratio = lid, ratio
        if best is None or best_ratio <= lam:
            break
        checked.add(best)
        picks.append(best)
        spent += leaves[best].cost
    return picks


def uniform(tree: dict, leaves: dict[str, Leaf], budget: int) -> list[str]:
    """Equal budget per top-level obligation, leaves in tree order."""
    groups: list[list[str]] = []

    def collect(node: dict, acc: list[str]) -> None:
        if "leaf" in node:
            acc.append(node["leaf"])
            return
        for c in node_children(node):
            collect(c, acc)

    for child in node_children(tree):
        acc: list[str] = []
        collect(child, acc)
        groups.append(acc)
    if not groups:
        return []
    share = budget / len(groups)
    remaining = {i: share for i in range(len(groups))}
    picks: list[str] = []
    progress = True
    while progress:
        progress = False
        for i, group in enumerate(groups):
            for lid in group:
                leaf = leaves[lid]
                if lid in picks:
                    continue
                if leaf.cost <= remaining[i] + 1e-9:
                    picks.append(lid)
                    remaining[i] -= leaf.cost
                    progress = True
                    break
    return picks


# ---------------------------------------------------------------- answer ops


def norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"[\u2018\u2019]", "'", s)
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def numbers_in(text: str) -> list[float]:
    out = []
    for tok in re.findall(r"\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten", str(text).lower()):
        out.append(float(tok) if tok[0].isdigit() else float(_NUM_WORDS[tok]))
    return out


def em(answer: str, gold: str) -> int:
    a = norm(answer)
    na0 = numbers_in(answer)
    if na0 and not re.search(r"[a-z]", a):
        ng0 = numbers_in(gold)
        return 1 if ng0 and na0 == ng0[:len(na0)] else 0
    for alt in re.split(r"\.\s+|;\s*", str(gold)):
        g = norm(alt)
        if not g:
            continue
        if a == g or (a and g and (a in g or g in a) and abs(len(a) - len(g)) <= 12):
            return 1
    na, ng = numbers_in(answer), numbers_in(gold)
    if na and not re.search(r"[a-z]", a):
        return 1 if ng and na == ng[:len(na)] else 0
    if na and ng and na == ng[:len(na)]:
        return 1
    return 0


def answer_from(spec: dict, leaves: dict[str, Leaf], corpus: Corpus) -> str | None:
    """Deterministic answer operator over discharged leaves."""
    ans = spec.get("answer")
    if not ans:
        return None
    op = ans["op"]
    if op == "literal":
        return ans["value"]
    if op == "affirm":
        return "Yes"
    if op == "deny":
        return "No"
    if op == "count":
        leaf = leaves[ans["leaf"]]
        return str(int(round(_aggregate_value(leaf, corpus))))
    if op == "count_leaves":
        return str(sum(1 for lid in ans["leaves"] if leaves[lid].status == "pass"))
    if op == "sum_leaf_values":
        total = sum(leaves[lid].value or 0 for lid in ans["leaves"] if leaves[lid].status == "pass")
        return f"{total:g}"
    if op == "sum":
        leaf = leaves[ans["leaf"]]
        return f"{_aggregate_value(leaf, corpus):g}"
    if op == "latest_value":
        ms = corpus.find(ans["pattern"])
        dated = [(m, _parse_date(m.date)) for m in ms]
        dated = [(m, d) for m, d in dated if d]
        if not dated:
            return None
        m, d = max(dated, key=lambda x: x[1])
        mm = re.search(ans["value"], m.line, re.I)
        return mm.group(1) if mm else None
    if op == "delta_days":
        dates = []
        for pat in ans["patterns"]:
            ms = corpus.find(pat)
            ds = []
            for m in ms:
                ds.extend(resolve_dates(m.line, _parse_date(m.date)))
            if ds:
                dates.append(min(ds))
        if len(dates) < 2:
            return None
        return str(abs((max(dates) - min(dates)).days))
    if op == "earlier":
        best = None
        for cand in ans["candidates"]:
            ms = corpus.find(cand["pattern"])
            ds = []
            for m in ms:
                base = _parse_date(m.date)
                if cand.get("date"):
                    mm = re.search(cand["date"], m.line, re.I)
                    found = [resolve_date(mm.group(1), base)] if mm else []
                else:
                    found = resolve_dates(m.line, base)
                ds.extend(d for d in found if d)
            if not ds:
                continue
            d = min(ds)
            if best is None or d < best[0]:
                best = (d, cand["label"])
        return best[1] if best else None
    if op == "value_of":
        for m in corpus.find(ans["pattern"]):
            mm = re.search(ans["value"], m.line, re.I)
            if mm:
                return mm.group(1)
        return None
    if op == "preference":
        ms = corpus.find(ans["rule"])
        if not ms:
            return None
        mm = re.search(ans["value"], ms[0].line, re.I)
        return mm.group(1) if mm else None
    raise ValueError(f"unknown answer op {op!r}")


def _aggregate_value(leaf: Leaf, corpus: Corpus) -> float:
    chk = leaf.check
    ms = corpus.find(chk["filter"])
    rx = re.compile(chk["number"], re.I)
    vals = []
    for m in ms:
        line_vals = []
        for mm in rx.finditer(m.line):
            v = _num_value(mm.group(1))
            if v is not None:
                line_vals.append(v)
        if line_vals and "and a half" in m.line.lower():
            line_vals[-1] += 0.5
        vals.extend(line_vals)
    return {"sum": sum, "count": len, "max": max, "min": min}[chk.get("agg", "sum")](vals)
