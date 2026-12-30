#!/usr/bin/env python3
"""Deterministic chaos fuzz: random human data and workflows against REBAR.

Why consistency oracles instead of expected answers
---------------------------------------------------
A fuzzer that asserts "this sentence must parse to amount 12.5" only tests the
parser against the author's opinion. This one asserts the things that must hold
whatever the parser decides:

  * what the engine reports, what it stores and what it answers later agree -
    a record the reply names is in the archive with the same values, a query
    never invents a row or drops one, a stated sum is the sum of the rows;
  * a gate is all-or-nothing - a decline changes nothing, a confirm applies
    exactly the change it showed, and a second user's "yes" never applies the
    first user's pending write;
  * a restart sees the same archive, never half a gate;
  * an export re-reads to the rows it claims to hold;
  * an upload's stated total is the total of the rows written to it.

Random records, values, units, dates, currencies, unicode, missing fields,
operation sequences, users and restarts are generated from a seed, so every
failure prints the exact seed and step that reproduces it.

Run:
    python3 tool_system/chaos_fuzz_test.py                 # 12 seeds/family
    CHAOS_SEEDS=200 python3 tool_system/chaos_fuzz_test.py # hundreds of cases
    CHAOS_SEED=records:7 python3 tool_system/chaos_fuzz_test.py  # one case
    CHAOS_FAMILIES=records,multiuser ...
Hermetic: every case gets its own data root under TMPDIR, REBAR_TOTEM off.
"""
import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import traceback
import zipfile

os.environ["REBAR_TOTEM"] = "0"
# nor the archive in the home folder: this suite files its own uploads
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", os.path.join(tempfile.gettempdir(), "rebar_chaos_archive_%d" % os.getpid()))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

STATUSES = {"done", "abstain", "pending_confirm", "declined"}

# Field pools wide enough to break a parser and narrow enough to stay sentences.
NAMES = ["Ana", "Pablo", "Lucia", "O'Brien", "Zo\u00eb", "\u674e\u660e",
         "Nina-Marie", "Bob", "Fatima", "Jos\u00e9", "A\u00efcha", "Sam",
         "\u05d3\u05d5\u05d3", "Jose\u0301", "Ana \U0001f680",
         "Maximilian Alexander", "O\u2019Brien"]

EXPENSE_ITEMS = ["coffee", "lunch", "taxi", "shoes", "dinner", "bus", "hotel",
                 "pizza", "rent", "book", "ticket", "parking", "caf\u00e9",
                 "\u6771\u4eac", "printer ink", "\U0001f355"]

SHOP_ITEMS = ["milk", "eggs", "bread", "soap", "juice", "apples", "butter",
              "cheese", "flour", "rice", "pasta", "cookies"]

UNITS = ["litres", "kg", "g", "packs", "bottles", "boxes", "ml", "dozen", ""]

CURRENCIES = ["USD", "EUR", "GBP", "BRL", "JPY", "UYU"]

DATES = ["03/04/1990", "2026-11-05", "20/12/2026", "1/2/2027",
         "29/02/2028", "31/12/2026", "12/24/2026", "07/07/2027",
         "29/02/2027", "31/04/2026", "2/5/1990"]

FACT_KEYS = ["sister", "wifi password", "office", "favourite pizza",
             "dentist", "car insurance"]

FACT_VALUES = ["Maria", "hunter2", "floor 3", "pepperoni", "O'Brien",
               "\u00e9clair", "\u4e2d\u6587\u503c", "12/03/2027",
               "\U0001f680 launch", "O\u2019Brien", "0", "-5", "true",
               "\u0627\u0644\u0631\u064a\u0627\u0636"]

TITLES = ["Acme", "Beta LLC", "Gamma Inc", "Widget", "Spring", "Dune",
          "Rent", "Laptop", "Lease", "Box 1"]

CITIES = ["Berlin", "Montevideo", "Rome", "S\u00e3o Paulo", "Tokyo",
          "New York", "M\u00fcnchen"]

# The create sentence for each tool: the phrasing the tool's own suites use.
CREATE = {
    "contacts": lambda v: "Add a contact for %s with a birthday on %s in %s"
                          % (v["name"], v["date"], v["city"]),
    "meetings": lambda v: "schedule a meeting with %s on %s at %s in %s"
                          % (v["name"], v["date"], v["time"], v["city"]),
    "expenses": lambda v: "i spent %s on %s" % (v["amount"], v["item"]),
    "invoices": lambda v: "create an invoice for %s amount %s due %s"
                          % (v["title"], v["amount"], v["date"]),
    "subscriptions": lambda v: "add a subscription: %s %s a month renewing %s"
                               % (v["title"], v["amount"], v["date"]),
    "travel": lambda v: "add a trip to %s on %s" % (v["city"], v["date"]),
    "issues": lambda v: "add an issue: %s assign to %s due %s"
                        % (v["title"], v["name"], v["date"]),
    "facts": lambda v: "remember that my %s is %s" % (v["key"], v["value"]),
    "shopping": lambda v: ("add %s %s of %s to my shopping list"
                           % (v["qty"], v["unit"], v["item"])).replace("  ", " "),
    "crm": lambda v: "add a deal: %s with %s worth %s"
                     % (v["title"], v["name"], v["amount"]),
    "inventory": lambda v: "add %s %s to inventory in %s"
                           % (v["qty"], v["item"], v["city"]),
    "books": lambda v: "add %s to my books due %s" % (v["title"], v["date"]),
    "orders": lambda v: "create an order for %s amount %s due %s"
                        % (v["title"], v["amount"], v["date"]),
    "goals": lambda v: "add a goal: %s owned by %s due %s"
                       % (v["title"], v["name"], v["date"]),
}

SET_LIKE = {"shopping", "books", "facts"}

MONEY_TOOLS = {"expenses": "amount", "invoices": "amount",
               "subscriptions": "amount", "crm": "value",
               "orders": "amount"}

QUERY_ALL = {
    "contacts": "what contacts do i have",
    "meetings": "what meetings do i have",
    "expenses": "what did i spend in total",
    "invoices": "what invoices do i have",
    "subscriptions": "what subscriptions do i have",
    "travel": "what trips do i have",
    "issues": "what issues do i have",
    "facts": "what facts do i know",
    "shopping": "what is on my shopping list",
    "crm": "what deals do i have",
    "inventory": "what is in my inventory",
    "books": "what books do i have",
    "orders": "what orders do i have",
    "goals": "what goals do i have",
}

# Edits that the tool's own suites use; a tool without one is edited by the
# generic shape, which may abstain - an abstain is checked, never assumed.
EDIT = {
    "contacts": lambda name, v: "change the %s contact to %s" % (name, v["date2"]),
    "facts": lambda name, v: "edit my %s to %s" % (name, v["value2"]),
    "shopping": lambda name, v: "change the %s to %s" % (name, v["qty2"]),
}

DELETE = lambda tool, name: "delete the %s %s" % (name, tool.rstrip("s"))

CONFIRM = ["yes", "confirm", "go ahead", "do it"]
DECLINE = ["no", "never mind", "decline", "cancel"]

SEED_WORDS = {"date2": 0, "value2": 0, "qty2": 0}


def values_for(rng, tool):
    """One random field assignment, drawn per tool from the pools above."""
    v = {
        "name": rng.choice(NAMES),
        "city": rng.choice(CITIES),
        "date": rng.choice(DATES),
        "date2": rng.choice(DATES),
        "time": "%02d:%02d" % (rng.randrange(24), rng.choice([0, 15, 30, 45])),
        "amount": rng.choice([0, 1, 2.5, 12.5, 19.99, 100, 1000.25, 999999,
                              0.01, 1234567.89, 42.75]),
        "qty": rng.choice([1, 2, 3, 10, 0.5]),
        "qty2": rng.choice([1, 4, 7]),
        "unit": rng.choice(UNITS),
        "currency": rng.choice(CURRENCIES),
        "title": rng.choice(TITLES),
        "item": rng.choice(EXPENSE_ITEMS if tool == "expenses"
                           else SHOP_ITEMS),
        "key": rng.choice(FACT_KEYS),
        "value": rng.choice(FACT_VALUES),
        "value2": rng.choice(FACT_VALUES),
    }
    return v


# -- the case object ---------------------------------------------------------

class Case:
    """One seeded run: worlds for the users it needs, and the failures it saw."""

    def __init__(self, family, seed, users=("alice",)):
        self.family = family
        self.seed = seed
        self.step = 0
        self.failures = []
        self.checks = 0
        self.root = tempfile.mkdtemp(prefix="chaos_%s_%d_" % (family, seed),
                                    dir=os.environ.get("TMPDIR")
                                    or tempfile.gettempdir())
        self.worlds = {u: tool_ctl.ToolCtl(user=u, data=self.root)
                       for u in users}

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # -- reporting -------------------------------------------------------
    def fail(self, code, detail=""):
        self.failures.append({"family": self.family, "seed": self.seed,
                              "step": self.step, "code": code,
                              "detail": str(detail)[:600]})

    # -- driving ---------------------------------------------------------
    def turn(self, user, text, files=None):
        self.step += 1
        try:
            if files:
                r = self.worlds[user].turn(text, files=files)
            else:
                r = self.worlds[user].turn(text)
            if os.environ.get("CHAOS_TRACE"):
                slim = {k: r.get(k) for k in ("tool", "reason", "note",
                                             "record", "changes")
                        if isinstance(r, dict) and k in r}
                print("    [%02d] %-5s %-52r -> %s %s"
                      % (self.step, user, text[:52],
                         (r or {}).get("status") if isinstance(r, dict) else r,
                         json.dumps(slim, default=str)[:260]))
            return r
        except Exception as e:
            self.fail("crash", "%r: %s: %s" % (text, type(e).__name__, e))
            return None

    def load(self, user, tool):
        try:
            return self.worlds[user]._load(tool) or []
        except Exception as e:
            self.fail("load_crash", "%s: %s: %s" % (tool, type(e).__name__, e))
            return []

    def tools(self):
        if not hasattr(self, "_tool_names"):
            self._tool_names = sorted(
                getattr(self.worlds[list(self.worlds)[0]], "tools") or {})
        return self._tool_names

    def state(self, user):
        return {t: self.load(user, t) for t in self.tools()}

    def restart(self, user):
        """A new controller on the same data root - the process keeps running,
        but every in-memory map (pendings, caches) is a fresh one."""
        self.worlds[user] = tool_ctl.ToolCtl(user=user, data=self.root)

    def check_status(self, r, where):
        self.checks += 1
        if not isinstance(r, dict):
            self.fail("not_a_dict", "%s -> %r" % (where, r))
            return False
        st = r.get("status")
        if st not in STATUSES:
            self.fail("unknown_status", "%s -> %r" % (where, st))
            return False
        return True

    # -- invariants ------------------------------------------------------
    def check_store(self, user, tool):
        self.checks += 1
        recs = self.load(user, tool)
        ids = [x.get("id") for x in recs if isinstance(x, dict)]
        if len(ids) != len(recs):
            self.fail("non_dict_record", "%s %s: %r" % (user, tool, recs[:3]))
        if len(ids) != len(set(ids)):
            self.fail("duplicate_id", "%s %s: %r" % (user, tool, ids))
        return recs

    def check_same(self, user, before, why):
        self.checks += 1
        after = self.state(user)
        if after != before:
            changed = [t for t in before if before.get(t) != after.get(t)]
            self.fail("state_changed_" + why, "%s: %s" % (user, changed))

    def check_create(self, user, tool, r, before):
        """A create either abstains, pends or writes exactly one record."""
        self.checks += 1
        if not self.check_status(r, "create"):
            return
        st = r.get("status")
        if st == "abstain":
            self.check_same(user, before, "on_abstain")
            return
        if st == "pending_confirm":
            self.check_same(user, before, "on_pending")
            return
        if st != "done":
            self.fail("create_unexpected_status", st)
            return
        after = self.load(user, tool)
        new_ids = [x.get("id") for x in after
                   if x.get("id") not in {y.get("id") for y in before.get(tool, [])}]
        rec = r.get("record") or {}
        old_ids = {y.get("id") for y in before.get(tool, [])}
        if r.get("duplicate"):
            if len(after) != len(before.get(tool, [])):
                self.fail("duplicate_create_added_rows",
                          "%d -> %d" % (len(before.get(tool, [])), len(after)))
            return
        if rec.get("id") in old_ids:
            # set-like tools (shopping, books, facts) fold a restated subject
            # onto the row that already holds it; the reply must still name
            # the row the archive holds, and no other tool may reuse an id
            if tool not in SET_LIKE:
                self.fail("create_reused_id", "%s -> %r" % (tool, rec.get("id")))
            stored = next((x for x in after if x.get("id") == rec.get("id")),
                          None)
            for k, val in rec.items():
                if k != "was" and stored is not None and k in stored \
                        and stored[k] != val:
                    self.fail("fold_store_mismatch",
                              "%s: reply %r stored %r"
                              % (k, val, stored[k]))
            return
        if len(new_ids) != 1:
            self.fail("create_added_rows", "new ids %r (count %d -> %d)"
                      % (new_ids, len(before.get(tool, [])), len(after)))
            return
        stored = next((x for x in after if x.get("id") == new_ids[0]), None)
        if stored is None:
            self.fail("create_not_stored", rec)
            return
        for k, val in rec.items():
            if k in ("was",):
                continue
            if k in stored and stored[k] != val:
                self.fail("create_store_mismatch",
                          "%s: reply %r stored %r" % (k, val, stored[k]))

    def resolve_gate(self, user, r, before, rng, tool):
        """Confirm or decline a pending write, then check the whole contract."""
        self.checks += 1
        action = r.get("action")
        target = (r.get("record") or {}).get("id")
        changes = {k: v for k, v in (r.get("changes") or {}).items()
                   if not str(k).startswith("_")}
        if rng.random() < 0.5:
            word = rng.choice(CONFIRM)
            r2 = self.turn(user, word)
            if not self.check_status(r2, "confirm"):
                return
            st = r2.get("status")
            if st == "done":
                after = {t: self.load(user, t) for t in (tool,)}
                old = {x.get("id"): x for x in before.get(tool, [])}
                new = {x.get("id"): x for x in after[tool]}
                if action == "delete":
                    if target not in new:
                        pass
                    else:
                        self.fail("delete_not_applied", target)
                    gone = set(old) - set(new)
                    added = set(new) - set(old)
                    if gone != {target} or added:
                        self.fail("delete_wrong_rows",
                                  "gone %r added %r target %r"
                                  % (gone, added, target))
                elif action == "edit":
                    if target is None:
                        changed = [rid for rid in new
                                   if rid in old and new[rid] != old[rid]]
                        if len(changed) == 1:
                            target = changed[0]
                        elif not changed:
                            # a confirm of a restatement (same value again)
                            # changes nothing, and that is the only thing it
                            # may do: no row may appear or disappear
                            if set(old) != set(new):
                                self.fail("edit_changed_id_set",
                                          "%r -> %r" % (sorted(old),
                                                        sorted(new)))
                            return
                        else:
                            self.fail("edit_no_single_target", changed)
                    if set(old) != set(new):
                        self.fail("edit_changed_id_set",
                                  "%r -> %r" % (sorted(old), sorted(new)))
                    elif target in new:
                        for k, v in changes.items():
                            if new[target].get(k) != v:
                                self.fail("edit_not_applied",
                                          "%s: wanted %r stored %r"
                                          % (k, v, new[target].get(k)))
                    else:
                        self.fail("edit_target_gone", target)
                elif action == "create":
                    added = set(new) - set(old)
                    if not added and tool in SET_LIKE and r2.get("record"):
                        # a set-like confirm may fold a near-miss repair onto
                        # the row it matched; the reply must name a real row
                        rid = r2["record"].get("id")
                        if rid not in new:
                            self.fail("confirm_fold_target", rid)
                        else:
                            for k, val in r2["record"].items():
                                if k != "was" and k in new[rid] \
                                        and new[rid][k] != val:
                                    self.fail("confirm_fold_mismatch", k)
                    elif len(added) > 1 or (not added
                                           and not r2.get("duplicate")):
                        self.fail("confirm_create_rows", sorted(added))
                    for rid in added:
                        for k, v in changes.items():
                            if k in new[rid] and new[rid][k] != v:
                                self.fail("confirm_create_mismatch",
                                          "%s: wanted %r stored %r"
                                          % (k, v, new[rid][k]))
            elif st == "abstain":
                self.fail("confirm_abstained_with_pending", r2.get("reason"))
            else:
                self.fail("confirm_unexpected", st)
        else:
            word = rng.choice(DECLINE)
            r2 = self.turn(user, word)
            if not self.check_status(r2, "decline"):
                return
            if r2.get("status") != "declined":
                self.fail("decline_status", r2.get("status"))
            self.check_same(user, before, "on_decline")

    def check_query(self, user, tool, r, unfiltered=True):
        self.checks += 1
        if not self.check_status(r, "query"):
            return
        if r.get("status") != "done":
            if unfiltered and self.load(user, tool):
                self.fail("query_abstained_with_rows", r.get("reason"))
            return
        recs = r.get("records")
        store = {x.get("id"): x for x in self.load(user, tool)}
        if recs is None:
            return
        ids = [x.get("id") for x in recs]
        if len(ids) != len(set(ids)):
            self.fail("query_duplicate_rows", ids)
        for x in recs:
            if x.get("id") not in store:
                self.fail("query_fabricated_row", x)
            else:
                for k, v in x.items():
                    if k in store[x["id"]] and store[x["id"]][k] != v:
                        self.fail("query_row_mismatch",
                                  "%s %s: %r != %r" % (x.get("id"), k, v,
                                                      store[x["id"]][k]))
        if unfiltered and set(ids) != set(store):
            self.fail("query_wrong_rows",
                      "answer %r store %r" % (sorted(ids), sorted(store)))
        if r.get("count") is not None and r["count"] != len(recs):
            self.fail("query_count", "%r vs %d rows" % (r["count"], len(recs)))
        field = r.get("sumField")
        if r.get("sum") is not None and field and len(recs) == r.get("count"):
            want = 0.0
            for x in recs:
                v = x.get(field)
                if isinstance(v, (int, float)):
                    want += v
            if abs(want - r["sum"]) > 1e-6:
                self.fail("query_sum", "rows %.6f reported %r"
                          % (want, r["sum"]))
            text = rebar_api.render(r)
            m = re.search(r"The total is \*\*(-?[\d.,]+)\*\*", text)
            if m:
                got = float(m.group(1).replace(",", ""))
                if abs(got - r["sum"]) > 1e-6:
                    self.fail("rendered_total", "%r vs sum %r"
                              % (m.group(1), r["sum"]))


# -- families ----------------------------------------------------------------

def case_records(c, rng):
    tool = rng.choice(sorted(CREATE))
    for _ in range(rng.randint(2, 4)):
        before = c.state("alice")
        v = values_for(rng, tool)
        r = c.turn("alice", CREATE[tool](v))
        c.check_create("alice", tool, r, before)
        if r and r.get("status") == "pending_confirm":
            c.resolve_gate("alice", r, before, rng, tool)
        c.check_store("alice", tool)
    for _ in range(rng.randint(6, 12)):
        kind = rng.choices(["query", "create", "edit", "delete", "dup"],
                           [5, 3, 2, 2, 1])[0]
        if kind == "query":
            r = c.turn("alice", QUERY_ALL[tool])
            c.check_query("alice", tool, r)
        elif kind == "create":
            before = c.state("alice")
            v = values_for(rng, tool)
            r = c.turn("alice", CREATE[tool](v))
            c.check_create("alice", tool, r, before)
            if r and r.get("status") == "pending_confirm":
                c.resolve_gate("alice", r, before, rng, tool)
        elif kind == "dup":
            recs = c.load("alice", tool)
            if recs:
                name = recs[0].get("item") or recs[0].get("title")
                before = c.state("alice")
                r = c.turn("alice", "add another %s" % name)
                if r and r.get("status") == "pending_confirm":
                    c.resolve_gate("alice", r, before, rng, tool)
        elif kind in ("edit", "delete"):
            recs = c.load("alice", tool)
            if not recs:
                continue
            rec = rng.choice(recs)
            name = rec.get("item") or rec.get("title") or rec.get("who") or ""
            before = c.state("alice")
            if kind == "delete":
                r = c.turn("alice", DELETE(tool, name))
            else:
                v = values_for(rng, tool)
                r = c.turn("alice", EDIT[tool](name, v)) if tool in EDIT \
                    else c.turn("alice", "change the %s %s to %s"
                                  % (name, tool, v["date2"]))
            if r and r.get("status") == "pending_confirm":
                c.resolve_gate("alice", r, before, rng, tool)
            elif r and r.get("status") == "done":
                pass
        c.check_store("alice", tool)
    r = c.turn("alice", QUERY_ALL[tool])
    c.check_query("alice", tool, r)


def case_multiuser(c, rng):
    users = ["alice", "bob"]
    for u in users:
        tool = rng.choice(sorted(CREATE))
        before = c.state(u)
        r = c.turn(u, CREATE[tool](values_for(rng, tool)))
        c.check_create(u, tool, r, before)
    for _ in range(rng.randint(6, 12)):
        u = rng.choice(users)
        other = "bob" if u == "alice" else "alice"
        tool = rng.choice(sorted(CREATE))
        before_other = c.state(other)
        kind = rng.choice(["create", "query", "pending", "delete"])
        if kind == "create":
            before = c.state(u)
            r = c.turn(u, CREATE[tool](values_for(rng, tool)))
            c.check_create(u, tool, r, before)
        elif kind == "query":
            c.check_query(u, tool, c.turn(u, QUERY_ALL[tool]))
        elif kind == "pending":
            # a pending write belongs to the session that made it
            recs = c.load(u, "facts")
            if recs:
                before = c.state(u)
                r = c.turn(u, "edit my %s to %s"
                             % (recs[0].get("title"), rng.choice(FACT_VALUES)))
                if r and r.get("status") == "pending_confirm":
                    r2 = c.turn(other, rng.choice(CONFIRM))
                    if r2 and r2.get("status") == "done":
                        c.fail("cross_user_confirm", "%s confirmed %s's gate"
                               % (other, u))
                    c.check_same(other, before_other, "cross_user_pending")
                    before_other = c.state(other)
                    c.resolve_gate(u, r, before, rng, "facts")
        else:
            recs = c.load(u, tool)
            if recs:
                name = recs[0].get("item") or recs[0].get("title") or ""
                before = c.state(u)
                r = c.turn(u, "delete the %s %s" % (name, tool.rstrip("s")))
                if r and r.get("status") == "pending_confirm":
                    c.resolve_gate(u, r, before, rng, tool)
        c.check_same(other, before_other, "cross_user_leak")


def case_restart(c, rng):
    tool = rng.choice(sorted(CREATE))
    for _ in range(rng.randint(2, 3)):
        before = c.state("alice")
        r = c.turn("alice", CREATE[tool](values_for(rng, tool)))
        c.check_create("alice", tool, r, before)
        if r and r.get("status") == "pending_confirm":
            c.resolve_gate("alice", r, before, rng, tool)
    snapshot = c.state("alice")
    c.restart("alice")
    if c.state("alice") != snapshot:
        c.fail("restart_lost_state")
    # a gate that was open when the controller went away must never apply to
    # some other record when the new one sees a "yes"
    recs = c.load("alice", tool)
    if recs:
        rec = rng.choice(recs)
        name = rec.get("item") or rec.get("title") or rec.get("who") or ""
        before = c.state("alice")
        r = c.turn("alice", DELETE(tool, name))
        if r and r.get("status") == "pending_confirm":
            pending_id = (r.get("record") or {}).get("id")
            c.restart("alice")
            r2 = c.turn("alice", rng.choice(CONFIRM))
            if r2 and r2.get("status") == "done":
                after = c.load("alice", tool)
                ids = {x.get("id") for x in after}
                old = {x.get("id") for x in before.get(tool, [])}
                gone = old - ids
                if gone not in ({pending_id}, set()):
                    c.fail("restart_confirm_wrong_record",
                          "pending %r removed %r" % (pending_id, gone))
            elif r2 and r2.get("status") == "abstain":
                c.check_same("alice", before, "restart_pending_abstain")
    c.check_query("alice", tool, c.turn("alice", QUERY_ALL[tool]))


def case_export(c, rng):
    tool = rng.choice(["expenses", "contacts", "invoices", "shopping",
                       "meetings"])
    for _ in range(rng.randint(2, 4)):
        before = c.state("alice")
        r = c.turn("alice", CREATE[tool](values_for(rng, tool)))
        c.check_create("alice", tool, r, before)
        if r and r.get("status") == "pending_confirm":
            c.resolve_gate("alice", r, before, rng, tool)
    c.turn("alice", QUERY_ALL[tool])
    if not c.load("alice", tool):
        return
    fmt = rng.choice(["csv", "json", "md", "xlsx"])
    r = c.turn("alice", "export all as %s" % fmt)
    if not c.check_status(r, "export"):
        return
    if r.get("status") != "done":
        c.fail("export_abstained", r.get("reason"))
        return
    downloads = r.get("downloads") or []
    if not downloads:
        c.fail("export_no_download", r.get("value"))
        return
    path = downloads[0].get("path")
    if not path or not os.path.isfile(path):
        c.fail("export_missing_file", path)
        return
    stored = c.load("alice", tool)
    try:
        with open(path, "rb") as fh:
            body = fh.read()
    except OSError as e:
        c.fail("export_unreadable", e)
        return
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    if path.endswith(".csv"):
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) - 1 != len(stored):
            c.fail("export_csv_rows", "%d rows for %d records"
                  % (len(rows) - 1, len(stored)))
    elif path.endswith(".json"):
        try:
            blob = json.loads(text)
        except ValueError as e:
            c.fail("export_json_broken", e)
            return
        if len(blob.get("rows") or []) != len(stored):
            c.fail("export_json_rows", len(blob.get("rows") or []))
        if blob.get("rows") and len(blob.get("headers") or []) \
                != len(blob["rows"][0]):
            c.fail("export_json_width", blob.get("headers"))
    elif path.endswith(".md"):
        n = len([ln for ln in text.splitlines()
                 if ln.startswith("| ") and "---" not in ln]) - 1
        if n != len(stored):
            c.fail("export_md_rows", "%d for %d" % (n, len(stored)))
    elif path.endswith(".xlsx"):
        try:
            z = zipfile.ZipFile(io.BytesIO(body))
            sheet = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
        except Exception as e:
            c.fail("export_xlsx_broken", e)
            return
        n = len(re.findall(r"<row ", sheet)) - 1
        if n != len(stored):
            c.fail("export_xlsx_rows", "%d for %d" % (n, len(stored)))
    # a record's own text must survive the export, not be mojibaked
    for rec in stored:
        name = rec.get("item") or rec.get("title")
        if name and re.search(r"[^\x00-\x7f]", str(name)) and text \
                and str(name) not in text:
            c.fail("export_unicode_lost", name)


def case_files(c, rng):
    """Random uploaded tables: a stated total must be the total of the rows.

    Clean rows are checked exactly. Malformed rows, duplicate columns and an
    empty file are checked for the contract instead: no crash, an answer that
    is a refusal or a finite figure, and never a row count larger than the
    rows written."""
    n = rng.randint(1, 6)
    rows = []
    for i in range(n):
        rows.append({
            "order_id": "SO-%d" % (100 + i),
            "customer": rng.choice(["Acme", "Beta", "Gamma", "Delta",
                                    "Zo\u00eb Ltd"]),
            "unit_price": rng.choice([1, 2.5, 10.25, 0.99, 100, 19.99]),
            "quantity": rng.choice([1, 2, 3, 5, 10]),
            "currency": "USD",
        })
    fmt = rng.choice(["csv", "csv_semi", "csv_bom", "csv_crlf", "xml",
                      "json", "md", "csv_quoted", "csv_dirty", "csv_dup",
                      "csv_empty"])
    headers = ["order_id", "customer", "unit_price", "quantity", "currency"]
    dirty = fmt == "csv_dirty"
    if dirty:
        for x in rows:
            if rng.random() < 0.4:
                x["unit_price"] = rng.choice(
                    ["", "n/a", "1,234.50", 999999999, -2, 0.001])
            if rng.random() < 0.3:
                x["quantity"] = rng.choice(["", "two", 0, 1.5])
    numeric = all(isinstance(x["unit_price"], (int, float))
                  and isinstance(x["quantity"], (int, float)) for x in rows)
    want = (round(sum(x["unit_price"] * x["quantity"] for x in rows), 2)
            if numeric else None)
    if fmt == "csv_empty":
        body, name = "", "orders.csv"
    elif fmt == "csv_dup":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(headers + ["unit_price"])
        for x in rows:
            w.writerow([x[h] for h in headers] + [x["unit_price"] * 2])
        body, name = buf.getvalue(), "orders.csv"
    elif fmt.startswith("csv"):
        buf = io.StringIO()
        delim = ";" if fmt == "csv_semi" else ","
        w = csv.writer(buf, delimiter=delim,
                       quoting=csv.QUOTE_ALL if fmt == "csv_quoted"
                       else csv.QUOTE_MINIMAL)
        w.writerow(headers)
        for x in rows:
            w.writerow([x[h] for h in headers])
        body = buf.getvalue()
        if fmt == "csv_bom":
            body = "\ufeff" + body
        if fmt == "csv_crlf":
            body = body.replace("\n", "\r\n")
        name = "orders.csv"
    elif fmt == "xml":
        parts = ['<?xml version="1.0" encoding="UTF-8"?>', "<orders>"]
        for x in rows:
            parts.append("  <order>")
            for h in headers:
                val = x[h]
                if h == "customer":
                    val = str(val).replace("&", "&amp;")
                parts.append("    <%s>%s</%s>" % (h, val, h))
            parts.append("  </order>")
        parts.append("</orders>")
        body, name = "\n".join(parts), "orders.xml"
    elif fmt == "json":
        body = json.dumps([{h: x[h] for h in headers} for x in rows])
        name = "orders.json"
    else:
        lines = ["| " + " | ".join(headers) + " |",
                 "|" + "|".join("---" for _ in headers) + "|"]
        for x in rows:
            lines.append("| " + " | ".join(str(x[h]) for h in headers) + " |")
        body, name = "\n".join(lines), "orders.md"
    stage = os.path.join(c.root, "stage")
    os.makedirs(stage, exist_ok=True)
    path = os.path.join(stage, name)
    with open(path, "wb") as fh:
        fh.write(body.encode("utf-8"))
    r = c.turn("alice", "Read that", files=[(name, path)])
    if r is None:
        return
    c.check_status(r, "upload")
    if r.get("status") != "done":
        c.fail("upload_refused", "%s: %s" % (fmt, r.get("reason")))
        return
    if fmt in ("json", "md"):
        text = rebar_api.render(r)
        if "holds" not in text:
            c.fail("upload_doc_summary", "%s: %r" % (fmt, text[:160]))
        return
    r = c.turn("alice", "Total sales?")
    c.check_status(r, "total")
    if r is None:
        return
    if fmt == "csv_empty":
        # an empty file refuses the question instead of reaching the web,
        # and still reads as a summary
        if r.get("status") == "done" and str(r.get("value") or "").strip() \
                not in ("", "0"):
            c.fail("empty_file_answered", r.get("value"))
        return
    if r.get("status") != "done":
        if numeric and fmt != "csv_dup":
            c.fail("total_abstained", "%s: %s" % (fmt, r.get("reason")))
        return
    text = r.get("value") or rebar_api.render(r)
    got = None
    for m in re.finditer(r"\|\s*USD\s*\|\s*(-?[\d.,]+)\s*\|\s*(\d+)\s*\|",
                         text):
        got = float(m.group(1).replace(",", ""))
        count = int(m.group(2))
        if count > n:
            c.fail("upload_row_count", "%s: %d vs %d rows"
                  % (fmt, count, n))
    if got is None:
        c.fail("upload_no_total", "%s: %r" % (fmt, text[:200]))
    elif got != got or got in (float("inf"), float("-inf")):
        c.fail("upload_nonfinite", "%s: %r" % (fmt, got))
    elif numeric and fmt not in ("csv_dup", "csv_dirty") \
            and abs(got - want) > 0.011:
        c.fail("upload_wrong_total", "%s: got %r want %r"
              % (fmt, got, want))


def case_regressions(c, rng):
    """Fixed gates for bugs the fuzzer found: each was seen live, not invented."""
    # 1. a decimal amount after the word "amount" kept only its fraction:
    #    RE_NUM is \\b(\\d+)\\b, so "2.5" was two hits and the last one won.
    r = c.turn("alice",
                 "create an invoice for Acme amount 2.5 due 07/07/2027")
    rec = (r or {}).get("record") or {}
    if rec.get("amount") != 2.5:
        c.fail("decimal_money", "amount %r (want 2.5)" % rec.get("amount"))
    # 2. an ordinary question after an ambiguous delete was read as a pick of
    #    the candidate because it merely contained the candidate's word, which
    #    armed a delete gate for the record the question was about. The two
    #    invoices are titled by the generic tool noun, so the question
    #    "what invoices do i have" contains the candidate word.
    c.turn("alice", "create an invoice for Rent amount 10 due 01/01/2027")
    r = c.turn("alice", "delete the invoice invoice")
    if (r or {}).get("status") != "abstain":
        c.fail("ambiguous_delete", (r or {}).get("status"))
    before = c.state("alice")
    r = c.turn("alice", "what invoices do i have")
    if (r or {}).get("status") != "done" or (r or {}).get("records") is None:
        c.fail("query_hijacked_by_pick", (r or {}).get("status"))
    r = c.turn("alice", "yes")
    if (r or {}).get("status") == "done":
        c.fail("pick_confirmed_by_accident", (r or {}).get("record"))
    c.check_same("alice", before, "after_accidental_confirm")
    # 3. a real choice still picks
    r = c.turn("alice", "delete the invoice invoice")
    if (r or {}).get("status") == "abstain":
        r = c.turn("alice", "the second one")
        if (r or {}).get("status") != "pending_confirm":
            c.fail("pick_stopped_working", (r or {}).get("status"))
        c.turn("alice", "no")


FAMILIES = {
    "records": (case_records, ("alice",)),
    "multiuser": (case_multiuser, ("alice", "bob")),
    "restart": (case_restart, ("alice",)),
    "export": (case_export, ("alice",)),
    "files": (case_files, ("alice",)),
    "regressions": (case_regressions, ("alice",)),
}


def run_case(family, seed, verbose=False):
    fn, users = FAMILIES[family]
    c = Case(family, seed, users)
    rng = random.Random("%s:%d" % (family, seed))
    try:
        fn(c, rng)
    except Exception as e:
        c.fail("harness_crash", "%s: %s\n%s" % (type(e).__name__, e,
                                               traceback.format_exc()[-800:]))
    finally:
        c.close()
    if verbose or c.failures:
        print("  %-10s seed=%-4d %s" % (family, seed,
                                        ("%d checks" % c.checks)
                                        if not c.failures
                                        else "%d failure(s)"
                                        % len(c.failures)))
        for f in c.failures[:8]:
            print("    step %-3d %-28s %s"
                  % (f["step"], f["code"], f["detail"]))
        if c.failures:
            print("    reproduce: CHAOS_SEED=%s:%d" % (family, seed))
    return c.failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int,
                    default=int(os.environ.get("CHAOS_SEEDS") or 12))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--families", default=os.environ.get("CHAOS_FAMILIES")
                    or ",".join(FAMILIES))
    ap.add_argument("--seed", default=os.environ.get("CHAOS_SEED"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.seed:
        fam, _, num = args.seed.partition(":")
        failures = run_case(fam, int(num or 0), verbose=True)
        return 1 if failures else 0
    total = failed = 0
    all_failures = []
    for family in [f.strip() for f in args.families.split(",") if f.strip()]:
        for seed in range(args.start, args.start + args.seeds):
            total += 1
            fails = run_case(family, seed, verbose=not args.quiet)
            if fails:
                failed += 1
                all_failures.extend(fails)
    codes = {}
    for f in all_failures:
        key = (f["family"], f["code"])
        codes[key] = codes.get(key, 0) + 1
    print("\nCHAOS: %d cases, %d failed, %d failure(s)"
          % (total, failed, len(all_failures)))
    for (fam, code), n in sorted(codes.items()):
        print("  %-10s %-30s %d" % (fam, code, n))
    print("CHAOS-FUZZ-DONE")
    return 1 if all_failures else 0


if __name__ == "__main__":
    sys.exit(main())
