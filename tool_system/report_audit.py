"""Audit the report layer: does the prose read sensibly, and how repetitive is it?

Read-only. Seeds a store of dated and undated records, renders it across a
grid of temperatures and seeds, and scores each document on:

  topshare   share of sentences opened by the single most used template
  scaff4     repeated word 4-grams with every fact clause removed, so the
             number measures the scaffold and not the store's own vocabulary
  dupsent    repeated sentences (should be 0: clauses are unique)
  secmono    sections whose years go backwards
  restarts   "It starts in"/"The record opens in" per section (0 or 1 is fine)
  bad        punctuation hazards from joins: ", ,"  ".."  " ,"  double space

Run:  python report_audit.py [--temps 0,0.4,0.8,1.2,1.6] [--seeds 1,2,3,4]
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import report  # noqa: E402

STORE = "/tmp/rebar_suites/report_audit/users/default"

ACTORS = ["Ardia", "Belor", "Celm", "Fenn", "Goran", "Halden"]
VERBS = ["closed the border with", "signed a treaty with", "withdrew from",
         "reopened the port of", "cut trade with", "sent envoys to"]
ITEMS = ["milk", "bread", "caf\u00e9", "jalape\u00f1os"]


def seed_store():
    if os.path.isdir(STORE):
        return STORE
    os.makedirs(STORE, exist_ok=True)
    facts = [{"id": "f%d" % (i + 1), "title": "event %d" % (i + 1),
              "value": "%s %s %s" % (ACTORS[i % 6], VERBS[(i // 6) % 6],
                                     ACTORS[(i + 1) % 6]),
              "year": 1930 + (i // 4)} for i in range(240)]
    meetings = [{"id": "m%d" % (i + 1), "title": "planning session %d" % (i + 1),
                 "who": ACTORS[i % 6], "date": "%d-05-14" % (1955 + i)}
                for i in range(30)]
    shopping = [{"id": "s%d" % (i + 1), "item": item}
                for i, item in enumerate(ITEMS * 2)]
    for name, rows in (("facts.json", facts), ("meetings.json", meetings),
                       ("shopping.json", shopping)):
        with open(os.path.join(STORE, name), "w", encoding="utf-8") as fh:
            json.dump(rows, fh)
    return STORE


SENT = re.compile(r"[^.!?]+[.!?]")
YEAR = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")

OPENERS = [
    ("in", r"^In (\d{4}),"),
    ("by", r"^By (\d{4}),"),
    ("following", r"^The following year,"),
    ("ayear", r"^A year on,"),
    ("later", r"^(?:\w+ years later, in (\d{4}),|Later, in (\d{4}),)"),
    ("also", r"^Also in (\d{4}),"),
    ("same", r"^That same year,"),
    ("starts", r"^It starts in (\d{4}):"),
    ("opens", r"^The record opens in (\d{4}):"),
    ("lead", r"^(?:Between|The record holds|\d{4} to \d{4}:)"),
]


def classify(sentence):
    for name, pat in OPENERS:
        m = re.match(pat, sentence)
        if m:
            year = next((int(g) for g in m.groups() if g and g.isdigit()), None)
            return name, year
    return "other", None


def grams4(text):
    words = re.findall(r"[a-z']+", text.lower())
    return [" ".join(words[i:i + 4]) for i in range(max(0, len(words) - 3))]


def audit(doc, records):
    prose = doc["prose"]
    bare = prose
    for rec in records:
        bare = bare.replace(rec.clause, " ")
    counts = {}
    years = []
    sents = [s.strip() for s in SENT.findall(prose) if s.strip()]
    for s in sents:
        name, year = classify(s)
        counts[name] = counts.get(name, 0) + 1
        if year is not None:
            years.append(year)
    g_all = grams4(prose)
    g_bar = grams4(bare)
    dup_all = 0.0 if not g_all else 1.0 - len(set(g_all)) / len(g_all)
    dup_bar = 0.0 if not g_bar else 1.0 - len(set(g_bar)) / len(g_bar)
    dupsent = 0.0 if not sents else 1.0 - len(set(sents)) / len(sents)
    top = max(counts.items(), key=lambda kv: kv[1]) if counts else ("-", 0)
    restarts = counts.get("starts", 0) + counts.get("opens", 0)
    bad = sum(prose.count(p) for p in (", ,", "..", " ,", "  "))
    # per-section chronology, read back from the finished markdown
    names = {rec.section for rec in records}
    blocks = [b for b in doc["markdown"].split("\n## ") if b.strip()]
    secmono = 0
    checked = 0
    for block in blocks:
        head = block.split("\n", 1)[0].strip()
        if head not in names:
            continue  # Contents, Provenance, Method carry no chronology
        checked += 1
        body = block.split("\n", 1)[1] if "\n" in block else block
        if "." in body:
            body = body.split(".", 1)[1]  # the lead names the span's end year first
        ys = [int(y) for y in YEAR.findall(body)]
        if any(ys[i] > ys[i + 1] for i in range(len(ys) - 1)):
            secmono += 1
    return {
        "sents": len(sents),
        "top": top[0],
        "top_share": top[1] / max(1, len(sents)),
        "dup_all": dup_all,
        "dup_scaffold": dup_bar,
        "dupsent": dupsent,
        "secmono": secmono,
        "sections": checked,
        "restarts": restarts,
        "bad": bad,
        "counts": counts,
    }


def main(argv):
    temps = [0.0, 0.4, 0.8, 1.2, 1.6]
    seeds = [1, 2, 3, 4]
    for i, arg in enumerate(argv):
        if arg == "--temps":
            temps = [float(x) for x in argv[i + 1].split(",")]
        elif arg == "--seeds":
            seeds = [int(x) for x in argv[i + 1].split(",")]
    store = seed_store()
    records = report.load_records(store)
    print("records %d  sections %s"
          % (len(records), sorted({r.section for r in records})))
    print("%5s %4s %6s %4s %5s %8s %7s %7s %7s %6s %4s  %s"
          % ("T", "seed", "words", "pg", "sents", "top", "topshr",
             "dupsent", "scaf4", "secmono", "bad", "restart"))
    rows = []
    for temp in temps:
        for seed in seeds:
            doc = report.render_report(records, "Record report", temp, seed=seed)
            a = audit(doc, records)
            rows.append((temp, seed, doc, a))
            print("%5.1f %4d %6d %4.1f %5d %8s %6.0f%% %6.1f%% %6.1f%% %6d %4d  %d"
                  % (temp, seed, doc["words"], doc["pages"], a["sents"],
                     a["top"], 100 * a["top_share"], 100 * a["dupsent"],
                     100 * a["dup_scaffold"], a["secmono"], a["bad"],
                     a["restarts"]))
    gates = sum(1 for t, s, d, a in rows if d["gate"]["ok"])
    print("gate ok %d/%d   sections with years out of order %d/%d"
          % (gates, len(rows), sum(1 for r in rows if r[3]["secmono"]),
             len(rows)))
    cold = next((r for r in rows if r[0] == temps[0]), rows[0])[2]
    hot = next((r for r in rows if r[0] == temps[-1]), rows[-1])[2]
    cset = {s.strip() for s in SENT.findall(cold["prose"])}
    hset = {s.strip() for s in SENT.findall(hot["prose"])}
    print("sentence overlap T=%.1f vs T=%.1f: %.0f%%"
          % (temps[0], temps[-1],
             100 * len(cset & hset) / max(1, len(cset | hset))))
    print("opener mix at T=%.1f: %s"
          % (temps[-1], sorted(rows[-1][3]["counts"].items(),
                               key=lambda kv: -kv[1])))
    return 0 if gates == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
