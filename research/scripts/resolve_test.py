"""Context resolver gates: alias chains, knowledge-backed, rationale shown.

Resolution order (all in tools/learn_cmd.py `_resolve_context`):
  facts store ("Solar" -> "Solaris LTD", "Solaris LTD provider" ->
  "Helios Energy") > record vocabulary (a known full name containing
  the alias token) > unchanged text. Every rewrite carries its
  rationale steps; unresolved aliases are left untouched (never
  invented), and the original text always stays the fallback.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, os.path.join(ROOT, "training"))
import torch  # noqa: F401
os.environ.setdefault("REBAR_RESOLVE", "1")
from rebartools.tool_ctl import ToolCtl

FAILS = []
ROOT_TMP = "/tmp/rebar_resolve_test"


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-58s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""), flush=True)


def main():
    shutil.rmtree(ROOT_TMP, ignore_errors=True)
    user = os.path.join(ROOT_TMP, "users", "default")
    os.makedirs(user, exist_ok=True)
    json.dump([{"id": "e1", "item": "Solaris LTD", "amount": 420.0,
                "date": "2026-12-01"},
               {"id": "e2", "item": "Helios Energy", "amount": 1337.0,
                "date": "2026-12-02"}], open(os.path.join(user, "expenses.json"), "w"))
    json.dump([{"id": "f1", "title": "Solar", "value": "Solaris LTD"},
               {"id": "f2", "title": "Solaris LTD provider",
                "value": "Helios Energy"}],
              open(os.path.join(user, "facts.json"), "w"))
    for fn in ("contacts.json", "issues.json"):
        json.dump([], open(os.path.join(user, fn), "w"))
    ctl = ToolCtl(user="default", data=ROOT_TMP)

    r = ctl._resolve_context("how much did i spend at Solar")
    gate("fact alias rewritten", "Solaris LTD" in r["text"]
         and " at Solar " not in " " + r["text"] + " ", r["text"])
    gate("rationale names the fact", any("fact" in s for s in r["steps"]),
         str(r["steps"]))

    r = ctl._resolve_context("how much did i spend on solar's provider")
    gate("multihop resolves to provider", "Helios" in r["text"],
         r["text"])
    gate("multihop rationale has >=2 steps", len(r["steps"]) >= 2,
         str(r["steps"]))

    r = ctl._resolve_context("how much did i spend at the provider of solar")
    gate("provider-of resolves", "Helios" in r["text"], r["text"])

    r = ctl._resolve_context("how much did i spend at globex")
    gate("unknown alias untouched (not invented)",
         r["text"] == "how much did i spend at globex", r["text"])

    r = ctl._resolve_context("how much did i spend at Solaris")
    gate("record-vocabulary alias rewritten",
         "Solaris LTD" in r["text"], r["text"])
    gate("vocab rationale names source",
         any("record" in s or "vocab" in s for s in r["steps"]),
         str(r["steps"]))

    r = ctl._resolve_context("add milk to my shopping list")
    gate("plain text unchanged", r["text"] ==
         "add milk to my shopping list" and r["steps"] == [])

    print("resolve_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"),
          flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
