#!/usr/bin/env python
"""Regression suite for training/loop_tick.py.

    .venv/bin/python training/loop_tick_test.py

The unattended contract: one leader per root, an interval that retries do not
stack behind, a quiet window that wraps midnight, a crash that is counted and
retried, a budget hit that is partial rather than failed, and a stop after
repeated failure that a person has to clear. Every tick is journaled.

The night itself is a fake here: this suite is about the decision to run it,
not about loop_nightly (which has its own suite).
"""

import datetime
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_tick as T  # noqa: E402

try:
    import fcntl
except ImportError:                     # pragma: no cover - non-POSIX
    fcntl = None

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def at(hour, minute=0, day=1):
    return datetime.datetime(2026, 1, day, hour, minute)


class FakeNight:
    """Records calls; answers from a queue of exits (0 when empty)."""

    def __init__(self, exits=None):
        self.calls = []
        self.exits = list(exits or [])

    def __call__(self, root, budget, now, capture, measured, ledger, summaries,
                 verify, salt, epoch, consent, backend):
        self.calls.append({"root": root, "budget": budget,
                           "capture": capture, "backend": backend,
                           "epoch": epoch})
        code = self.exits.pop(0) if self.exits else 0
        return code, {"phases": {"observe": {"events": 0}}, "skipped": []}


def journal_rows(root):
    path = os.path.join(root, "reports", "ticks.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    root = tempfile.mkdtemp(prefix="loop-tick-")
    try:
        # -- first tick runs, second waits ------------------------------
        fake = FakeNight()
        loop_root = os.path.join(root, "once")
        r1 = T.tick(loop_root, interval=3600, now=at(12), nightly_run=fake)
        check("the first tick runs the night",
              r1["action"] == "ran" and r1["exit"] == 0, r1)
        check("the night got the budget",
              fake.calls and fake.calls[0]["budget"] == 7200, fake.calls)
        r2 = T.tick(loop_root, interval=3600, now=at(12, 30), nightly_run=fake)
        check("a tick inside the interval is skipped",
              r2["action"] == "skipped" and r2["reason"] == "not_due", r2)
        check("the skipped tick did not run the night", len(fake.calls) == 1,
              len(fake.calls))
        r3 = T.tick(loop_root, interval=3600, now=at(13, 1), nightly_run=fake)
        check("a tick past the interval runs", r3["action"] == "ran"
              and len(fake.calls) == 2, (r3, len(fake.calls)))
        rows = journal_rows(loop_root)
        check("every tick is journaled",
              [row["action"] for row in rows] == ["ran", "skipped", "ran"],
              rows)

        # A clock that jumped backwards must not stall the loop until it
        # catches up: a future last_start is treated as due.
        future_root = os.path.join(root, "future")
        T.save_state(future_root, {"last_start": at(18).isoformat()})
        future_fake = FakeNight()
        rf = T.tick(future_root, interval=3600, now=at(12),
                    nightly_run=future_fake)
        check("a future last_start does not stall the loop",
              rf["action"] == "ran", rf)

        # -- leader: a held lock makes this tick a no-op -----------------
        if fcntl is not None:
            lock_path = os.path.join(loop_root, T.LOCK_NAME)
            holder = open(lock_path, "a+")
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                r4 = T.tick(loop_root, interval=0, now=at(14),
                            nightly_run=fake)
            finally:
                fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                holder.close()
            check("a second tick skips while the lock is held",
                  r4["action"] == "skipped" and r4["reason"] == "locked"
                  and len(fake.calls) == 2, (r4, len(fake.calls)))
        else:                              # pragma: no cover
            check("a second tick skips while the lock is held", True, "no fcntl")

        # -- quiet window, including one that wraps midnight ------------
        quiet_root = os.path.join(root, "quiet")
        rq = T.tick(quiet_root, interval=0, quiet="12:00-13:00", now=at(12, 30),
                    nightly_run=fake)
        check("the quiet window skips",
              rq["action"] == "skipped" and rq["reason"] == "quiet", rq)
        rq2 = T.tick(quiet_root, interval=0, quiet="22:00-06:00",
                     now=at(2), nightly_run=fake)
        check("a quiet window wraps midnight",
              rq2["reason"] == "quiet", rq2)
        rq3 = T.tick(quiet_root, interval=0, quiet="22:00-06:00",
                     now=at(7), nightly_run=fake)
        check("outside the window it runs", rq3["action"] == "ran", rq3)

        # -- crash: counted, cleared and retried ------------------------
        crash_root = os.path.join(root, "crash")
        T.save_state(crash_root, {"running": True, "pid": 999999,
                                  "last_start": at(12).isoformat(),
                                  "consecutive_failures": 0})
        rc = T.tick(crash_root, interval=86400, now=at(12, 1),
                    nightly_run=fake)
        check("a dead running marker is recovered and retried",
              rc.get("crash_recovered") is True and rc["action"] == "ran",
              rc)
        check("the crash counts as a failure, and a good retry clears it",
              rc["consecutive_failures"] == 0 and T.load_state(
                  crash_root).get("last_crash_at"), rc)
        state = T.load_state(crash_root)
        check("the state no longer claims a running night",
              state["running"] is False and state["pid"] is None, state)

        # -- repeated failure stops, and stays stopped -----------------
        fail_root = os.path.join(root, "fail")
        bad = FakeNight([1, 1, 1, 0])
        rf1 = T.tick(fail_root, interval=0, max_failures=3, now=at(12),
                     nightly_run=bad)
        rf2 = T.tick(fail_root, interval=0, max_failures=3, now=at(12, 1),
                     nightly_run=bad)
        rf3 = T.tick(fail_root, interval=0, max_failures=3, now=at(12, 2),
                     nightly_run=bad)
        rf4 = T.tick(fail_root, interval=0, max_failures=3, now=at(12, 3),
                     nightly_run=bad)
        check("failures accumulate and stop the loop",
              [rf1["stopped"], rf2["stopped"], rf3["stopped"]] ==
              [False, False, True], [rf1, rf2, rf3])
        check("a stopped loop reports exit 4 without running",
              rf4["action"] == "stopped" and rf4["exit"] == 4
              and len(bad.calls) == 3, (rf4, len(bad.calls)))
        check("the stop is journaled",
              [row["action"] for row in journal_rows(fail_root)][-1] == "stopped")

        # -- budget hit is partial, not failed -------------------------
        budget_root = os.path.join(root, "budget")
        partial = FakeNight([3])
        rb = T.tick(budget_root, interval=0, budget=42, now=at(12),
                    nightly_run=partial)
        state = T.load_state(budget_root)
        check("a budget hit is recorded as partial",
              rb["action"] == "ran" and rb["exit"] == 3
              and state.get("partial") == 1
              and state["consecutive_failures"] == 0, (rb, state))
        check("the budget reached the night",
              partial.calls[0]["budget"] == 42, partial.calls)

        # -- post-night stages: propose, promote, monitor ---------------
        stage_root = os.path.join(root, "stages")
        calls = []

        def ok_stage(left):
            calls.append(("ok", left))
            return {"action": "ran"}

        def bad_stage(left):
            calls.append(("bad", left))
            raise RuntimeError("boom")

        rs = T.tick(stage_root, interval=0, budget=100, now=at(12),
                    nightly_run=FakeNight(),
                    stages={"propose": ok_stage, "promote": bad_stage,
                            "monitor": ok_stage})
        check("every stage runs after a passing night",
              [kind for kind, _ in calls] == ["ok", "bad", "ok"], calls)
        check("a stage error is recorded, not raised",
              "boom" in (rs["stages"]["promote"].get("error") or ""),
              rs["stages"])
        last_row = json.loads(open(os.path.join(
            stage_root, "reports", "ticks.jsonl")).read().splitlines()[-1])
        check("stage results reach the journal row",
              set((last_row.get("stages") or {})) ==
              {"propose", "promote", "monitor"}, last_row)
        state = T.load_state(stage_root)
        check("the stage marker is cleared after the stages",
              state.get("stage") is None and state.get("last_stages"),
              state)

        # A zero budget leaves no stage time: the night still runs, the
        # stages say so instead of spending past the cap.
        zero_calls = []
        rz = T.tick(os.path.join(root, "zero"), interval=0, budget=0,
                    now=at(12), nightly_run=FakeNight(),
                    stages={"propose": lambda left: zero_calls.append(left)})
        check("a spent budget skips the stages",
              zero_calls == [] and rz["stages"]["propose"] == {"skipped": "budget"},
              rz.get("stages"))

        # A crash inside a stage is visible on the next tick, and the stage
        # is retried because every stage is idempotent.
        crash_stage_root = os.path.join(root, "stage-crash")
        T.save_state(crash_stage_root, {"running": True, "pid": 999999,
                                        "stage": "promote",
                                        "last_start": at(12).isoformat()})
        retried = []
        rc2 = T.tick(crash_stage_root, interval=0, now=at(12, 1),
                     nightly_run=FakeNight(),
                     stages={"promote": lambda left: retried.append(left)})
        check("a crashed stage is named and retried",
              rc2.get("stage_crashed") == "promote" and retried,
              (rc2, retried))
        check("the state no longer claims the crashed stage",
              T.load_state(crash_stage_root).get("stage") is None,
              T.load_state(crash_stage_root))

        # -- a root inside a checkout is refused -----------------------
        checkout = os.path.join(root, "checkout")
        os.makedirs(checkout)
        open(os.path.join(checkout, ".git"), "w").close()
        try:
            T.tick(os.path.join(checkout, "loop"), now=at(12),
                   nightly_run=fake)
            refused = False
        except Exception as exc:           # noqa: BLE001
            refused = "checkout" in str(exc)
        check("a loop root inside a checkout is refused", refused)

        # -- CLI: a bad quiet window is a named error, not a traceback --
        code = T.main(["--root", os.path.join(root, "cli"),
                       "--quiet", "soon"])
        check("cli refuses an unreadable quiet window", code == 2, code)
        code = T.main(["--root", os.path.join(root, "cli"),
                       "--backend", "nonsense"])
        check("cli refuses an unreadable backend", code == 2, code)

        # -- deployment templates only name flags the tick declares ---
        # A unit or cron line that passes a renamed flag would fail at the
        # operator's first timer firing, so the template is checked here
        # instead of trusting the comment above it.
        deploy = os.path.join(os.path.dirname(HERE), "deploy")
        template_text = ""
        for rel in ("systemd/rebar-loop-tick.service",
                    "cron/rebar-loop.cron"):
            with open(os.path.join(deploy, rel)) as fh:
                template_text += fh.read()
        with open(os.path.join(HERE, "loop_tick.py")) as fh:
            source = fh.read()
        declared = set(re.findall(
            r'add_argument\("(--[a-z0-9-]+)"', source))
        used = set(re.findall(r"(--[a-z0-9-]+)", template_text))
        check("deployment templates only name declared flags",
              used <= declared, sorted(used - declared))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
