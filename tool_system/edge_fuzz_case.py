"""The seeded case harness behind the edge fuzz suites.

One place for the world setup, the result normalisation, the numeric and
date oracles and the per-case failure report, so a suite file is only its
generated inputs and the properties it checks.
"""
import datetime
import json
import math
import os
import re
import shutil
import sys
import tempfile
import traceback

os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_BASE_DATE", datetime.date.today().isoformat())

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine_inproc as engine  # noqa: E402

STATUSES = {"done", "abstain", "pending_confirm", "declined", "partial",
            "plan_repair", "conflict", "smalltalk", "error"}
CONFIRM = ["yes", "confirm", "go ahead", "do it"]
DECLINE = ["no", "cancel", "nope"]

# Result keys that are a timestamp of the run rather than a fact about it.
VOLATILE = {"valid_from", "valid_to", "created_at", "updated_at", "ts",
            "latency", "elapsed", "trace"}

DATE_FIELDS = {"date", "due", "birthday", "renewal", "applied", "start"}
TIME_FIELDS = {"time"}
NUMBER_FIELDS = {"amount", "qty", "value", "days", "count"}

FAILS = []
CHECKS = 0


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append("%s :: %s" % (name, str(detail)[:400]))
        print("FAIL %s :: %s" % (name, str(detail)[:400]), flush=True)


# -- normalization -----------------------------------------------------------

def norm(value):
    """A result with run timestamps removed, recursively."""
    if isinstance(value, list):
        return [norm(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {k: norm(v) for k, v in value.items() if k not in VOLATILE}


def core(rec):
    """A stored row without identity or time, for paraphrase comparison."""
    return {k: v for k, v in (rec or {}).items()
            if k not in VOLATILE and k != "id"}


# -- numeric oracles ---------------------------------------------------------

_NUM_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")


def _token_value(tok):
    """The value a written figure most plausibly means, or None."""
    try:
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok):
            return float(tok.replace(",", ""))
        return float(tok.replace(",", "."))
    except ValueError:
        return None


def truncated_prefix(stored, text):
    """The written figure whose proper prefix equals `stored`, if any.

    A stored amount of 12 for a written 12.999 is the defect: the parser
    matched a prefix of the number and the rest was silently dropped. The
    oracle is general - it does not know which figure was meant, only that a
    stored number may not be a strict prefix of one that was written.
    """
    if not isinstance(stored, (int, float)) or isinstance(stored, bool):
        return None
    for m in _NUM_TOKEN.finditer(text or ""):
        tok = m.group(0).rstrip(".,")
        full = _token_value(tok)
        if full is None or abs(stored - full) < 1e-9:
            continue
        for end in range(1, len(tok)):
            if not tok[end - 1].isdigit():
                continue
            part = _token_value(tok[:end])
            if part is not None and abs(stored - part) < 1e-9:
                return tok
    return None


def bad_date(value):
    if not isinstance(value, str) or not re.match(r"^\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        datetime.date.fromisoformat(value[:10])
        return False
    except ValueError:
        return True


def bad_time(value):
    if not isinstance(value, str):
        return False
    m = re.fullmatch(r"(\d{2}):(\d{2})", value)
    if not m:
        return True
    return not (0 <= int(m.group(1)) <= 23 and 0 <= int(m.group(2)) <= 59)


# -- the case object ---------------------------------------------------------

class Case:
    """One seeded run: the worlds it needs and the failures it saw."""

    def __init__(self, family, seed, users=("alice",)):
        self.family = family
        self.seed = seed
        self.step = 0
        self.root = tempfile.mkdtemp(prefix="edge_%s_%d_" % (family, seed),
                                    dir=os.environ.get("TMPDIR")
                                    or tempfile.gettempdir())
        self.worlds = {u: engine.ToolCtl(user=u, data=self.root)
                       for u in users}

    def tick(self, n=1):
        global CHECKS
        CHECKS += n

    def expect(self, name, ok, detail=""):
        """One named check, counted whether it passes or fails."""
        self.tick()
        if not ok:
            self.fail(name, detail)

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def fail(self, code, detail=""):
        gate("%s seed=%s step=%d %s" % (self.family, self.seed, self.step,
                                       code), False, detail)

    def handle(self, user, text, **kw):
        self.step += 1
        try:
            r = self.worlds[user].handle(text, **kw)
            if os.environ.get("EDGE_TRACE"):
                print("    [%02d] %-5s %-52r -> %s %s %s"
                      % (self.step, user, text[:52],
                         (r or {}).get("status"), (r or {}).get("tool"),
                         (r or {}).get("action")), flush=True)
            return r
        except Exception as exc:  # noqa: BLE001 - a crash is the finding
            self.fail("crash", "%r: %s: %s\n%s"
                      % (text, type(exc).__name__, exc,
                         traceback.format_exc()[-500:]))
            return None

    def load(self, user, tool):
        try:
            return self.worlds[user]._load(tool) or []
        except Exception as exc:  # noqa: BLE001
            self.fail("load_crash", "%s: %s: %s" % (tool, type(exc).__name__,
                                                   exc))
            return []

    def tools(self):
        return sorted(getattr(self.worlds[list(self.worlds)[0]], "tools") or {})

    def state(self, user):
        return {t: self.load(user, t) for t in self.tools()}

    def check_status(self, r, where):
        self.tick()
        if not isinstance(r, dict):
            self.fail("not_a_dict", "%s -> %r" % (where, r))
            return False
        st = r.get("status")
        if st not in STATUSES:
            self.fail("unknown_status", "%s -> %r" % (where, st))
            return False
        return True

    def check_state_unchanged(self, user, before, why):
        self.tick()
        after = self.state(user)
        if after != before:
            changed = [t for t in before if before.get(t) != after.get(t)]
            self.fail("state_changed_" + why, "%s: %s" % (user, changed))

    def check_store(self, user, tool, text=""):
        self.tick()
        """Stored rows are well-formed: unique ids, real dates and times,
        finite numbers, and no number that is a truncation of a written one."""
        recs = self.load(user, tool)
        ids = [x.get("id") for x in recs if isinstance(x, dict)]
        if len(ids) != len(recs):
            self.fail("non_dict_record", "%s: %r" % (tool, recs[:3]))
        if len(ids) != len(set(ids)):
            self.fail("duplicate_id", "%s: %r" % (tool, ids))
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            for k, v in rec.items():
                if k in DATE_FIELDS and v and bad_date(v):
                    self.fail("impossible_date", "%s %s=%r" % (tool, k, v))
                if k in TIME_FIELDS and v and bad_time(v):
                    self.fail("impossible_time", "%s %s=%r" % (tool, k, v))
                if k in NUMBER_FIELDS and isinstance(v, (int, float)) \
                        and not isinstance(v, bool) and not math.isfinite(v):
                    self.fail("non_finite_number", "%s %s=%r" % (tool, k, v))
                if text and k in NUMBER_FIELDS:
                    tok = truncated_prefix(v, text)
                    if tok:
                        self.fail("truncated_figure",
                                  "%s %s=%r from %r" % (tool, k, v, tok))
        return recs

    def check_create(self, user, tool, r, before, text):
        self.tick()
        """A create abstains, pends or writes rows the reply really names."""
        if not self.check_status(r, "create %r" % text):
            return
        st = r.get("status")
        if st in ("abstain", "declined"):
            self.check_state_unchanged(user, before, "on_abstain")
            return
        if st == "pending_confirm":
            self.check_state_unchanged(user, before, "on_pending")
            return
        if st == "plan_repair":
            # A multi-step plan may have run an earlier step before a later
            # one needed a clearer ask; the plan list in the reply names what
            # ran. What is still owed is that every archive it touched is
            # well-formed.
            for name in self.tools():
                self.check_store(user, name)
            return
        if st not in ("done", "partial"):
            self.fail("create_unexpected_status", "%r -> %r" % (text, st))
            return
        after = self.load(user, tool)
        old_ids = {x.get("id") for x in before.get(tool, [])}
        new = [x for x in after if x.get("id") not in old_ids]
        rows = r.get("records")
        if rows:
            ids = [x.get("id") for x in rows]
            if len(ids) != len(set(ids)):
                self.fail("create_duplicate_rows", ids)
            stored = {x.get("id") for x in after}
            for row in rows:
                if row.get("id") not in stored:
                    self.fail("create_reported_row_missing", row)
            if set(ids) != {x.get("id") for x in new}:
                self.fail("create_row_set", "reported %r stored %r"
                          % (sorted(ids), sorted(x.get("id") for x in new)))
            low = text.lower()
            for row in rows:
                label = row.get("item") or row.get("title") or ""
                if label and str(label).lower() not in low:
                    self.fail("create_invented_entry",
                              "%r is not in %r" % (label, text))
        else:
            rec = r.get("record") or {}
            if r.get("duplicate"):
                return
            if rec.get("id") in old_ids:
                stored = next((x for x in after if x.get("id")
                               == rec.get("id")), None)
                for k, v in rec.items():
                    if k in ("was",) or stored is None:
                        continue
                    if k in stored and stored[k] != v:
                        self.fail("create_fold_mismatch",
                                  "%s: reply %r stored %r"
                                  % (k, v, stored[k]))
                return
            if len(new) != 1:
                self.fail("create_added_rows", "%d new: %r"
                          % (len(new), [x.get("id") for x in new]))
                return
            stored = new[0]
            for k, v in rec.items():
                if k in ("was",):
                    continue
                if k in stored and stored[k] != v:
                    self.fail("create_store_mismatch",
                              "%s: reply %r stored %r" % (k, v, stored[k]))
        self.check_store(user, tool, text)

    def resolve(self, user, r, before, rng, tool, text):
        self.tick()
        """Confirm or decline a pending write and check the whole contract."""
        confirm = rng.random() < 0.5
        word = rng.choice(CONFIRM if confirm else DECLINE)
        r2 = self.handle(user, word)
        if not self.check_status(r2, "gate %r" % word):
            return
        st = r2.get("status")
        if not confirm:
            if st != "declined":
                self.fail("decline_status", "%r after %r -> %r"
                          % (word, text, st))
            self.check_state_unchanged(user, before, "on_decline")
            return
        if st == "abstain":
            self.check_state_unchanged(user, before, "on_confirm_abstain")
            return
        if st == "pending_confirm":
            return  # the gate asked a further question
        if st != "done":
            self.fail("confirm_unexpected", "%r -> %r" % (word, st))
            return
        action = r.get("action")
        target = (r.get("record") or {}).get("id")
        changes = {k: v for k, v in (r.get("changes") or {}).items()
                   if not str(k).startswith("_")}
        after = {x.get("id"): x for x in self.load(user, tool)}
        old = {x.get("id"): x for x in before.get(tool, [])}
        if action == "delete":
            if target in after:
                self.fail("delete_not_applied", target)
            if set(old) - set(after) != {target} or set(after) - set(old):
                self.fail("delete_wrong_rows",
                          "gone %r added %r target %r"
                          % (set(old) - set(after), set(after) - set(old),
                             target))
        elif action == "edit":
            if set(old) != set(after):
                self.fail("edit_changed_id_set", "%r -> %r"
                          % (sorted(old), sorted(after)))
            elif target in after:
                for k, v in changes.items():
                    if after[target].get(k) != v:
                        self.fail("edit_not_applied", "%s: wanted %r stored %r"
                                  % (k, v, after[target].get(k)))
        elif action == "create":
            added = set(after) - set(old)
            if len(added) > 1:
                self.fail("confirm_create_rows", sorted(added))
            for rid in added:
                for k, v in changes.items():
                    if k in after[rid] and after[rid][k] != v:
                        self.fail("confirm_create_mismatch",
                                  "%s: wanted %r stored %r"
                                  % (k, v, after[rid][k]))
        self.check_store(user, tool, text)

    def check_query(self, user, tool, r):
        self.tick()
        if not self.check_status(r, "query %s" % tool):
            return
        if r.get("status") != "done":
            return
        rows = r.get("records")
        store = {x.get("id"): x for x in self.load(user, tool)}
        if rows is None:
            return
        ids = [x.get("id") for x in rows]
        if len(ids) != len(set(ids)):
            self.fail("query_duplicate_rows", ids)
        for row in rows:
            if row.get("id") not in store:
                self.fail("query_fabricated_row", row)
            else:
                for k, v in row.items():
                    if k in store[row["id"]] and store[row["id"]][k] != v:
                        self.fail("query_row_mismatch",
                                  "%s %s: %r != %r"
                                  % (row.get("id"), k, v,
                                     store[row["id"]][k]))
        if r.get("count") is not None and r["count"] != len(rows):
            self.fail("query_count", "%r vs %d rows" % (r["count"], len(rows)))
        if r.get("sum") is not None and rows:
            field = r.get("sumField")
            want = sum(x.get(field) or 0 for x in rows
                       if isinstance(x.get(field), (int, float)))
            if abs(want - r["sum"]) > 1e-6:
                self.fail("query_sum", "rows %.6f reported %r"
                          % (want, r["sum"]))


