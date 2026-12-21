#!/usr/bin/env python3
"""Operand-binding ablation for numeric LME answers.

The answer algebra is easy; binding which atoms participate is the wall.
This script isolates that choice: a fixed set of atoms and a fixed set of
operators, varied only by the binding rule that selects operands.

Rules (operand selection)
  all        every amount in evidence
  user       amounts stated by the user
  dedupe     user amounts, deduped by (value, object stem)
  sent       user amounts whose sentence shares a stem with the question
  obj        user amounts whose object phrase shares a stem with the question
  sess       user amounts in sessions with >= 2 question stems
  sess+dedupe sess, deduped
  cat        obj-relevant objects, then every user amount in their sessions
             (category expansion), deduped

Operators: sum, diff(max-min), count distinct objects, max, latest by date.

Reported per rule: pool recall (gold equals some operator output) and
prior-selected accuracy (operator chosen from question shape only).
Dev/test split: cases are ordered by a hash of question_id, first 40% dev.
"""
import json
import re

DATA = "/data/longmemeval/data/longmemeval_oracle.json"
MONEY_RX = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
STOP = set("""the a an i my me we you your our of to in on for and or with at by from
is was were did do does how much many total all time""".split())


def terms(t):
    return {w for w in re.findall(r"[a-z]+", str(t).lower()) if w not in STOP and len(w) > 2}


def stem(w):
    for suf in ("ies", "ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)] + ("y" if suf == "ies" else "")
    return w


def sterms(t):
    return {stem(w) for w in terms(t)}


def canon_num(s):
    s = str(s).lower().replace(",", "")
    m = re.search(r"\$\s?(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)), "money"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?|hours?|minutes?)", s)
    if m:
        return float(m.group(1)), m.group(2).rstrip("s")
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%?\s*", s)
    if m:
        return float(m.group(1)), "count"
    return None


def obj_phrase(sent, start, end):
    """Nearest noun-ish phrase around an amount."""
    left = sent[max(0, start - 60):start]
    right = sent[end:end + 40]
    m = re.search(r"([A-Za-z][A-Za-z' -]{2,40})$", left)
    before = m.group(1).strip() if m else ""
    m = re.search(r"^([A-Za-z][A-Za-z' -]{2,40})", right)
    after = m.group(1).strip() if m else ""
    return (before + " " + after).strip()


def atoms(case):
    out = []
    for sid, turns, date in zip(case["haystack_session_ids"], case["haystack_sessions"], case["haystack_dates"]):
        for ti, t in enumerate(turns):
            for m in MONEY_RX.finditer(t["content"]):
                v = float(m.group(1).replace(",", ""))
                sent = [x for x in re.split(r"(?<=[.!?])\s+", t["content"]) if m.group(0) in x]
                sent = sent[0] if sent else t["content"]
                out.append(dict(v=v, unit="money", sid=sid, date=date, role=t.get("role", "user"),
                                sent=sent, obj=obj_phrase(sent, m.start(), m.end()), ti=ti))
    return out


def select(rule, A, qt):
    if rule == "all":
        return A
    U = [a for a in A if a["role"] == "user"]
    if rule == "user":
        return U
    if rule == "dedupe":
        seen, out = set(), []
        for a in U:
            k = (round(a["v"], 2), stem(re.split(r"\W+", a["obj"].strip().lower())[-1] or ""))
            if k in seen:
                continue
            seen.add(k); out.append(a)
        return out
    if rule == "sent":
        return [a for a in U if sterms(a["sent"]) & qt]
    if rule == "obj":
        return [a for a in U if sterms(a["obj"]) & qt]
    if rule == "sess":
        return [a for a in U if sterms(a["sent"]) & qt or sterms(a["obj"]) & qt]
    if rule == "sess+dedupe":
        seen, out = set(), []
        for a in select("sess", A, qt):
            k = (round(a["v"], 2), stem(re.split(r"\W+", a["obj"].strip().lower())[-1] or ""))
            if k in seen:
                continue
            seen.add(k); out.append(a)
        return out
    if rule == "cat":
        objs = {a["sid"] for a in U if sterms(a["obj"]) & qt}
        seen, out = set(), []
        for a in U:
            if a["sid"] not in objs:
                continue
            k = (round(a["v"], 2), stem(re.split(r"\W+", a["obj"].strip().lower())[-1] or ""))
            if k in seen:
                continue
            seen.add(k); out.append(a)
        return out
    raise ValueError(rule)


def outputs(sel):
    if not sel:
        return {}
    vals = [a["v"] for a in sel]
    uniq = sorted(set(vals))
    out = dict(sum=sum(vals), sumu=sum(uniq), max=max(vals), min=min(vals),
               n=len(vals), nu=len(uniq))
    if len(uniq) >= 2:
        out["diff"] = uniq[-1] - uniq[0]
    latest = max(sel, key=lambda a: (a["date"], a["ti"]))
    out["latest"] = latest["v"]
    return out


def prior(q):
    q = q.lower()
    if re.search(r"more .*than|difference|compared|how much more", q):
        return ["diff"]
    if re.search(r"most recent|latest|last time", q):
        return ["latest"]
    if re.search(r"how many|number of", q):
        return ["nu", "n"]
    if re.search(r"highest|maximum|most expensive", q):
        return ["max"]
    return ["sumu", "sum"]


def main():
    D = json.load(open(DATA))
    cases = []
    for r in D:
        g = canon_num(r["answer"])
        if not g or g[1] != "money":
            continue
        A = atoms(r)
        if not A:
            continue
        cases.append((r, g[0], A, sterms(r["question"])))
    cases.sort(key=lambda c: str(c[0]["question_id"]))
    split = int(len(cases) * 0.4)
    rules = ["all", "user", "dedupe", "sent", "obj", "sess", "sess+dedupe", "cat"]
    res = {}
    for part, rows in (("dev", cases[:split]), ("test", cases[split:]), ("all", cases)):
        for rule in rules:
            rec = hit = prior_hit = 0
            for r, g, A, qt in rows:
                o = outputs(select(rule, A, qt))
                rec += 1
                hit += any(abs(v - g) <= 0.51 for v in o.values())
                for op in prior(r["question"]):
                    if op in o and abs(o[op] - g) <= 0.51:
                        prior_hit += 1
                        break
            res["%s:%s" % (part, rule)] = dict(n=len(rows), recall=hit / max(1, rec),
                                              prior=prior_hit / max(1, rec))
    for k, v in res.items():
        print("%-22s n=%3d pool=%.3f prior=%.3f" % (k, v["n"], v["recall"], v["prior"]))


if __name__ == "__main__":
    main()
