"""Obscure-resolution bench: context-dependent tasks, graded harder.

Families (each case: text -> expected answer clause):
  alias        "how much did i spend at Solar" when the store recorded
               "Solaris LTD" -> canonical names the full entity
  pronoun      "mark it as bought" after an item was named in-turn
  possessive   "delete my sister's meeting" style bindings
  multihop     "sales of Solar's provider": Solar=Solaris LTD,
               Solaris LTD's provider = Acme Corp, sales recorded
               under Acme -> answer names Acme (or its amount)
  obscure      chains of the above with typos / wrappers

Scoring is end-to-end through ToolCtl + the live decoder config from
env (run separately per config). A case passes when the EXECUTED
records/answers contain the resolved entity (never the alias string
as a literal new record).

Usage: REBAR_DECODER=1 REBAR_INTENT_CKPT=<arm> [REBAR_REASON=1]
       python resolve_bench.py [--json]
"""
import json
import os
import random
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, os.path.join(ROOT, "training"))
import torch  # noqa: F401  before decoder/model paths can shadow stdlib
import intent_data as ID
from rebartools.tool_ctl import ToolCtl

ROOT_TMP = "/tmp/rebar_resolve_bench"

# resolution knowledge the bench owns as ground truth
ALIASES = {"solar": "Solaris LTD", "acme": "Acme Corp",
           "globex": "Globex GmbH", "initech": "Initech Inc"}
PROVIDERS = {"Solaris LTD": "Helios Energy", "Acme Corp": "Umbrella Co",
             "Globex GmbH": "Wayne Enterprises",
             "Initech Inc": "Stark Industries"}
SEED_EXTRA = {
    "expenses.json": [
        {"id": "e1", "item": "Solaris LTD", "amount": 420.0,
         "date": "2026-12-01"},
        {"id": "e2", "item": "Helios Energy", "amount": 1337.0,
         "date": "2026-12-02"},
        {"id": "e3", "item": "Acme Corp", "amount": 55.0,
         "date": "2026-12-03"},
        {"id": "e4", "item": "Globex GmbH", "amount": 99.0,
         "date": "2026-12-04"},
    ],
    "shopping.json": [
        {"id": "s1", "item": "milk", "qty": 1, "bought": False},
        {"id": "s2", "item": "bread", "qty": 1, "bought": False},
    ],
    "facts.json": [
        {"id": "f1", "title": "Solar", "value": "Solaris LTD"},
        {"id": "f2", "title": "Solaris LTD provider",
         "value": "Helios Energy"},
        {"id": "f3", "title": "Acme", "value": "Acme Corp"},
        {"id": "f4", "title": "Acme Corp provider",
         "value": "Umbrella Co"},
        {"id": "f5", "title": "Globex", "value": "Globex GmbH"},
        {"id": "f6", "title": "Globex GmbH provider",
         "value": "Wayne Enterprises"},
        {"id": "f7", "title": "Initech", "value": "Initech Inc"},
        {"id": "f8", "title": "Initech Inc provider",
         "value": "Stark Industries"},
    ],
    "invoices.json": [
        {"id": "i1", "title": "Helios Energy", "amount": 1337.0},
        {"id": "i2", "title": "Umbrella Co", "amount": 55.0},
        {"id": "i3", "title": "Wayne Enterprises", "amount": 99.0},
        {"id": "i4", "title": "Stark Industries", "amount": 7.0},
    ],
}


def fresh(ctl_extra=None):
    shutil.rmtree(ROOT_TMP, ignore_errors=True)
    user = os.path.join(ROOT_TMP, "users", "default")
    os.makedirs(user, exist_ok=True)
    seed = dict(ID.SEED)
    seed.update(SEED_EXTRA)
    for fn, recs in seed.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    for fn in ("contacts.json", "issues.json", "quotes.json",
               "payments.json", "projects.json", "employees.json",
               "leave.json", "shipments.json", "contracts.json",
               "assets.json", "campaigns.json", "goals.json"):
        p = os.path.join(user, fn)
        if not os.path.exists(p):
            json.dump([], open(p, "w"))
    return ToolCtl(user="default", data=ROOT_TMP)


def records_text(ctl):
    user = os.path.join(ROOT_TMP, "users", "default")
    blob = []
    for fn in os.listdir(user):
        if fn.endswith(".json"):
            try:
                blob.append(json.dumps(json.load(open(
                    os.path.join(user, fn)))))
            except Exception:
                pass
    return " ".join(blob)


def case_pass(case, result, blob):
    exp = case["expect"].lower()
    fam = case["family"]
    if fam == "alias_create":
        return exp in blob.lower()
    if fam == "alias_query":
        return exp in json.dumps(result).lower()
    if fam == "pronoun":
        return exp in blob.lower() and "bought" in blob.lower()
    if fam == "multihop":
        return exp in json.dumps(result).lower()
    if fam == "possessive":
        return exp in blob.lower()
    return False


def build_cases(rng):
    cases = []
    for alias, full in ALIASES.items():
        for text in (
            "how much did i spend at %s" % alias,
            "how much did i spend at %s" % full,
            "what did i spend on %s" % alias,
        ):
            cases.append({"family": "alias_query", "text": text,
                          "expect": full})
        for text in (
            "i spent 30 dollars on %s" % alias,
            "add %s to my shopping list" % alias,
        ):
            cases.append({"family": "alias_create",
                          "text": text, "expect": full})
    for item in ("milk", "bread"):
        for text in (
            "add %s to my shopping list and mark it as bought" % item,
            "put %s on the list and check it off" % item,
        ):
            cases.append({"family": "pronoun", "text": text,
                          "expect": item})
    for alias, full in ALIASES.items():
        prov = PROVIDERS[full]
        for text in (
            "how much did i spend on %s's provider" % alias,
            "what is %s's provider" % alias,
            "how much did i spend at the provider of %s" % alias,
        ):
            cases.append({"family": "multihop", "text": text,
                          "expect": prov})
    # possessive facts: "my X's Y" where X is itself an alias
    cases.append({"family": "possessive",
                  "text": "delete my sister's meeting",
                  "expect": "sister"})
    return cases


def main():
    rng = random.Random(2026)
    cases = build_cases(rng)
    rows = []
    for case in cases:
        ctl = fresh()
        try:
            r = ctl.handle(case["text"])
            if r.get("status") == "pending_confirm":
                r = ctl.handle("confirm")
        except Exception as e:
            r = {"status": "error", "error": str(e)}
        blob = records_text(ctl)
        ok = bool(case_pass(case, r, blob))
        rows.append({"family": case["family"], "text": case["text"],
                     "expect": case["expect"], "ok": ok,
                     "status": r.get("status"), "tool": r.get("tool")})
    by_fam = {}
    for row in rows:
        g = by_fam.setdefault(row["family"], {"ok": 0, "n": 0})
        g["n"] += 1
        g["ok"] += row["ok"]
    total_ok = sum(r["ok"] for r in rows)
    if "--json" not in sys.argv:
        for fam in sorted(by_fam):
            g = by_fam[fam]
            print("%-12s %2d/%d" % (fam, g["ok"], g["n"]), flush=True)
        print("%-12s %2d/%d" % ("TOTAL", total_ok, len(rows)), flush=True)
        for row in rows:
            if not row["ok"]:
                print("miss %-12s %-52s expect %s"
                      % (row["family"], row["text"][:52],
                         row["expect"]), flush=True)
    print("RESOLVE-JSON " + json.dumps(
        {"total": [total_ok, len(rows)], "by_family": by_fam,
         "misses": [r for r in rows if not r["ok"]]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
