#!/usr/bin/env python3
"""World-table answer probe (WTAE, third pass).

Question: for LongMemEval rows, is the gold answer expressible as a simple
aggregate over an event table extracted from the evidence documents? If yes,
the reader is not needed for computation and a solver + selector is viable.
If no, table construction is the binding constraint.

Candidate generation never reads the gold answer. Gold is used only to score
membership. A one-session control measures how much of the hit rate is just
"many numbers in a long context".

CPU only, stdlib, no model.
"""
import json
import os
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROWS = Path("/home/eclipse/Documents/GitHub/rebar/research/lme_llm_judge/qa_bench_main_full_local.json")
DOCS = Path("/data/agent-work/tmp/lme_qa_llm_judge_full")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/world-table-probe.json")

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
             "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30}


def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[^a-z0-9.: ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def num_norm(s):
    s = norm(s)
    m = re.fullmatch(r"(\d+)(?:\.0+)?", s)
    return int(m.group(1)) if m else None


def parse_date(text):
    text = text.lower()
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", text)
    if m:
        y, mo, d = map(int, m.groups())
        try:
            return date(y, mo, d)
        except ValueError:
            return None
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", text)
    if m:
        try:
            return date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
        except ValueError:
            return None
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})", text)
    if m:
        return date(int(m.group(2)), MONTHS[m.group(1)], 1)
    return None


def docs_for(idx):
    d = DOCS / f"qa_{idx:04d}" / "docs"
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.md")):
        out.append((p.name, p.read_text(errors="ignore")))
    return out


def sentences(text):
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 10]


def numbers(text):
    out = []
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\b", text):
        v = float(m.group(1))
        unit = ""
        tail = text[m.end():m.end() + 18].lower()
        um = re.match(r"\s*(days?|weeks?|months?|years?|hours?|minutes?|seconds?|dollars?|usd|items?|projects?|times?)", tail)
        if um:
            unit = um.group(1).rstrip("s")
        out.append((v, unit))
    return out


def all_dates(text):
    out = []
    for m in re.finditer(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}", text.lower()):
        d = parse_date(m.group(0))
        if d:
            out.append(d)
    return out


def operator(q):
    q = q.lower()
    if re.search(r"how many|number of|count", q):
        return "count"
    if re.search(r"how long|duration|total time|how much time", q):
        return "duration"
    if re.search(r"\bfirst\b|before|earlier|which .* first|order", q):
        return "order"
    if re.search(r"current|latest|most recent|now|last time|as of", q):
        return "current"
    if re.search(r"\btotal\b|altogether|in all|sum", q):
        return "sum"
    if re.search(r"change|previous|used to|before .* now|update", q):
        return "change"
    if re.search(r"when|what date|which month|what year", q):
        return "date"
    if re.search(r"recommend|suggest|prefer", q):
        return "preference"
    return "other"


def candidates(op, sents, dates, nums):
    c = set()
    if op == "count":
        for k in range(1, min(len(sents), 12) + 1):
            c.add(str(k))
            c.add(f"{k} times")
        for n, _ in nums:
            if n == int(n) and 0 <= n <= 30:
                c.add(str(int(n)))
    elif op == "duration":
        ds = sorted(set(dates))
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                days = (ds[j] - ds[i]).days
                if days <= 0:
                    continue
                for label, v in (("days", days), ("weeks", round(days / 7)),
                                 ("months", round(days / 30.4)), ("years", round(days / 365))):
                    if v >= 1:
                        c.add(f"{v} {label}")
                        c.add(str(v))
    elif op == "order":
        ds = sorted(set(dates))
        for d in ds[:8]:
            c.add(str(d))
            c.add(d.strftime("%B %Y").lower())
    elif op == "date":
        for d in dates:
            c.add(str(d))
            c.add(d.strftime("%B %d %Y").lower())
            c.add(d.strftime("%B %Y").lower())
    elif op == "sum":
        by_unit = defaultdict(float)
        for n, u in nums:
            by_unit[u] += n
        for u, v in by_unit.items():
            c.add(f"{int(v) if v == int(v) else v} {u}".strip())
            c.add(str(int(v) if v == int(v) else v))
    elif op in ("current", "change"):
        for n, u in nums[-20:]:
            c.add(f"{int(n) if n == int(n) else n} {u}".strip())
        for d in dates[-10:]:
            c.add(d.strftime("%B %Y").lower())
    elif op == "other":
        for n, u in nums:
            c.add(f"{int(n) if n == int(n) else n} {u}".strip())
        for d in dates:
            c.add(d.strftime("%B %Y").lower())
    return c


def hit(gold, cands):
    g = norm(gold)
    if g in cands:
        return True
    gn = num_norm(g)
    if gn is not None and str(gn) in cands:
        return True
    # duration equivalence: convert gold "2 weeks" to days and compare
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?", g)
    if m:
        v, u = float(m.group(1)), m.group(2)
        days = v * {"day": 1, "week": 7, "month": 30.4, "year": 365}[u]
        for c in cands:
            cm = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?", c)
            if cm:
                cd = float(cm.group(1)) * {"day": 1, "week": 7, "month": 30.4, "year": 365}[cm.group(2)]
                if abs(cd - days) <= max(1.0, 0.1 * days):
                    return True
    return False


def main():
    rows = json.loads(ROWS.read_text())["rows"]
    stats = defaultdict(lambda: {"n": 0, "full": 0, "one": 0})
    per_row = []
    for r in rows:
        if r.get("type") == "single-session-preference":
            continue
        docs = docs_for(r["index"])
        if not docs:
            continue
        if os.environ.get("ORACLE") == "1":
            want = set(r.get("answer_session_ids") or [])
            docs = [(n, t) for n, t in docs if any(w in t.splitlines()[0] for w in want)] or docs
        op = operator(r["question"])
        sents, dates, nums = [], [], []
        for _, text in docs:
            sents += sentences(text)
            dates += all_dates(text)
            nums += numbers(text)
        full = candidates(op, sents, dates, nums)
        # one-session control: a single session (the first), same generator
        _, t0 = docs[0]
        one = candidates(op, sentences(t0), all_dates(t0), numbers(t0))
        s = stats[(r["type"], op)]
        s["n"] += 1
        s["full"] += hit(r["gold"], full)
        s["one"] += hit(r["gold"], one)
        per_row.append({"qid": r["qid"], "type": r["type"], "op": op,
                        "full": hit(r["gold"], full), "one": hit(r["gold"], one),
                        "n_cands": len(full)})
    table = []
    for (typ, op), s in sorted(stats.items()):
        if s["n"] < 3:
            continue
        table.append({"type": typ, "op": op, "n": s["n"],
                      "full_hit": round(s["full"] / s["n"], 3),
                      "one_session_hit": round(s["one"] / s["n"], 3),
                      "lift": round((s["full"] - s["one"]) / s["n"], 3)})
    overall = {"n": len(per_row),
               "full": round(sum(x["full"] for x in per_row) / len(per_row), 3),
               "one": round(sum(x["one"] for x in per_row) / len(per_row), 3)}
    OUT.write_text(json.dumps({"overall": overall, "by_type_op": table, "rows": per_row}, indent=1))
    print("overall", overall)
    for t in table:
        print(t)
    print("->", OUT)


if __name__ == "__main__":
    main()
