#!/usr/bin/env python3
"""Diagnostic: why is a gold BFCL argument not a source span?

Reads gold only to *measure* source coverage, never to decide a value.
For each gold argument of the 400 simple instances it records the first
recovery rung that would produce it from the user text + schema:

  exact_span      the gold string occurs in the text (case-insensitive)
  case_norm       it occurs after case/space normalisation
  unit_number     a number slot: the numeral occurs with a unit suffix
                  ("6cm" -> 6, "$2,000,000" -> 2000000)
  number_word     a number written as a word ("two" -> 2)
  enum_map        the gold is the schema enum, spelled differently in text
  multiword_gap   all gold tokens occur in order but not contiguously
  date_resolve    a date expression resolvable against a reference date
  absent          nothing in the text carries it

Usage: TMPDIR=... python diag_gold_sources.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
for p in (os.path.join(ROOT, "tool_system"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import bfcl_run as B  # noqa: E402

DATA = os.environ.get("BFCL_DATA") or "/data/bfcl_v3"
WORD = re.compile(r"[a-z0-9]+(?:[._:/+-][a-z0-9]+)*")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
NUM_WORD = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
            "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
            "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
            "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
            "ninety": 90, "hundred": 100, "thousand": 1000}


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def gold_tokens(s: str) -> list[str]:
    return norm(s).split()


def classify(gold_value, field, ftype, text: str) -> str:
    g = str(gold_value)
    low = text.lower()
    if g.lower() in low:
        return "exact_span"
    if norm(g) and norm(g) in norm(text):
        return "case_norm"
    toks = gold_tokens(g)
    text_toks = WORD.findall(low)
    if all(t in text_toks for t in toks):
        # all tokens present but not contiguous
        return "multiword_gap"
    kind = str(ftype).split("@", 1)[0]
    if kind == "number":
        try:
            gv = float(str(g).replace(",", ""))
        except ValueError:
            gv = None
        if gv is not None and any(abs(float(n.replace(",", "")) - gv) < 1e-9
                                 for n in NUM.findall(low.replace(",", ""))):
            return "unit_number"
        for w, v in NUM_WORD.items():
            if gv is not None and abs(v - gv) < 1e-9 and re.search(r"\b%s\b" % w, low):
                return "number_word"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", g) and re.search(
            r"\b(today|yesterday|tomorrow|next|last|this)\b", low):
        return "date_resolve"
    return "absent"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "gold_sources.json"))
    args = ap.parse_args()
    simple = B.load_instances(os.path.join(DATA, "BFCL_v3_simple.json"))
    gold = B.gold_map(os.path.join(DATA, "gold_simple.json"))
    rung = Counter()
    by_type = defaultdict(Counter)
    rows = []
    for inst in simple:
        fname = inst["function"][0]["name"]
        specs = B._instance_specs(inst["function"])
        if fname not in specs:
            continue
        spec, arg_map, dropped = specs[fname]
        q = inst["question"][0][0]["content"]
        gts = gold.get(inst["id"]) or []
        if not gts or list(gts[0])[0] != fname:
            continue
        fields = spec.get("fields") or {}
        for arg, value in gts[0][fname].items():
            if arg in dropped:
                continue
            field = arg_map.get(arg, arg)
            ftype = fields.get(field, "value@x")
            r = classify(value, field, ftype, q)
            rung[r] += 1
            by_type[str(ftype).split("@", 1)[0]][r] += 1
            rows.append({"id": inst["id"], "fn": fname, "arg": arg,
                         "field": field, "type": ftype, "gold": value,
                         "rung": r})
    print("gold args:", sum(rung.values()))
    for k, v in rung.most_common():
        print(f"  {k:14s} {v}")
    print("by field type:")
    for t, c in by_type.items():
        print(" ", t, dict(c))
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump({"rungs": dict(rung), "by_type": {k: dict(v) for k, v in by_type.items()},
                   "rows": rows}, fh, indent=1)
    print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
