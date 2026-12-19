#!/usr/bin/env python3
"""One unattended tick of the offline loop: leader, interval, budget, resume.

The nightly driver is a job; this is the thing that decides *whether* to run
it, and it is written so a cron entry, a systemd timer or a supervisor can
call it every few minutes and get one of a small set of honest answers:

    ran       the night ran (exit is the night's exit: 0 pass, 3 budget)
    skipped   not due yet, inside the quiet window, or another tick holds
              the lock (a skip is exit 0: nothing is wrong)
    stopped   too many consecutive failures; a person must look (exit 4)

Guarantees, and why each one is here:

* **One tick per root.** An exclusive ``flock`` on ``<root>/tick.lock``: a
  second caller skips instead of running the night twice. The kernel drops
  the lock when the process dies, so a crash never leaves the root locked.
* **Crash is visible, then resumed.** The state file says ``running`` with a
  pid before the night starts. The next tick that gets the lock knows the
  previous owner is gone (it holds the lock now), counts the crash as a
  failure, clears the stale marker and runs again instead of waiting out the
  interval for a night that never finished.
* **Interval from the last attempt.** ``last_start`` decides due-ness, so a
  retried night does not stack up behind a long interval.
* **Budget is the night's.** ``--budget-seconds`` is handed to the nightly
  unchanged; a partial night (exit 3) is recorded as partial, not failed.
* **Repeated failure stops.** ``--max-failures`` consecutive nonzero exits
  set ``stopped``; every later tick exits 4 without running until the state
  file is cleared by a person. A loop that keeps retrying a broken stage
  unattended spends the budget proving nothing.
* **Every tick is journaled.** ``<root>/reports/ticks.jsonl`` gets one row
  per invocation: what it decided, why, the exit, the seconds.

Nothing here promotes anything. The night stops at a frozen split; the
promotion stages are still the missing pieces listed in loop_README.md.

Usage:
    python training/loop_tick.py --root "$REBAR_LOOP_ROOT" \
        --capture "$REBAR_CAPTURE" --interval-seconds 86400 \
        --quiet 09:00-18:00 --budget-seconds 7200 --max-failures 3
"""

import argparse
import datetime
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import loop_nightly as nightly  # noqa: E402
from loop_schema import (  # noqa: E402
    SCHEMA_VERSION,
    append_jsonl,
    ensure_root,
    loop_root,
    now_iso,
    read_json,
    write_json,
)
from loop_verify import load_backend  # noqa: E402

try:
    import fcntl
except ImportError:                     # pragma: no cover - non-POSIX
    fcntl = None

EXIT_RAN = 0
EXIT_STOPPED = 4
STATE_SCHEMA = 1
LOCK_NAME = "tick.lock"
STATE_PATH = os.path.join("state", "tick.json")
JOURNAL_PATH = os.path.join("reports", "ticks.jsonl")


def _state_path(root):
    return os.path.join(root, STATE_PATH)


def _journal_path(root):
    return os.path.join(root, JOURNAL_PATH)


def load_state(root):
    path = _state_path(root)
    data = read_json(path) if os.path.exists(path) else None
    if not isinstance(data, dict):
        data = {}
    out = {"schema": STATE_SCHEMA, "runs": 0, "consecutive_failures": 0,
           "stopped": False, "running": False, "pid": None,
           "last_start": None, "last_end": None, "last_exit": None,
           "last_skip": None}
    out.update(data)
    return out


def save_state(root, state):
    state["schema"] = STATE_SCHEMA
    write_json(_state_path(root), state)


class _Lock:
    """Exclusive, non-blocking lock on the root; released by the kernel."""

    def __init__(self, root):
        self.path = os.path.join(root, LOCK_NAME)
        self.fh = None

    def acquire(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+")
        if fcntl is None:               # pragma: no cover - non-POSIX
            self.fh = fh
            return True
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self):
        if self.fh is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()
            self.fh = None


def parse_quiet(text):
    """``HH:MM-HH:MM`` -> (start_minute, end_minute), or None.

    The window may wrap midnight (22:00-06:00), which is the shape a real
    quiet window has.
    """
    text = (text or "").strip()
    if not text:
        return None
    try:
        start, end = text.split("-", 1)
        sh, sm = [int(part) for part in start.split(":")]
        eh, em = [int(part) for part in end.split(":")]
    except (ValueError, AttributeError):
        raise ValueError("quiet must be HH:MM-HH:MM, got %r" % text)
    for h, m in ((sh, sm), (eh, em)):
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError("quiet time out of range: %r" % text)
    return sh * 60 + sm, eh * 60 + em


def in_quiet(window, moment):
    if not window:
        return False
    start, end = window
    minute = moment.hour * 60 + moment.minute
    if start == end:
        return False
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end     # wraps midnight


def _parse_now(text):
    if not text:
        return datetime.datetime.now()
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        raise ValueError("--now must be ISO-8601, got %r" % text)


def _due(state, moment, interval):
    last = state.get("last_start")
    if not last:
        return True
    try:
        last_dt = datetime.datetime.fromisoformat(str(last))
    except ValueError:
        return True
    if last_dt.tzinfo is not None and moment.tzinfo is None:
        moment = moment.replace(tzinfo=last_dt.tzinfo)
    elif last_dt.tzinfo is None and moment.tzinfo is not None:
        last_dt = last_dt.replace(tzinfo=moment.tzinfo)
    delta = (moment - last_dt).total_seconds()
    # A negative delta is a clock that moved backwards; waiting out an
    # interval that has not happened yet would stall the loop until the
    # clock caught up, so a future stamp is treated as due.
    return delta >= interval or delta < 0


def tick(root=None, capture="", backend=None, interval=86400, quiet=None,
         budget=7200, max_failures=3, now=None, epoch=1, salt="",
         nightly_run=None, stages=None):
    """One tick. Returns the report dict; never raises for a skipped tick.

    ``stages`` is an optional ordered mapping of extra callables to run after a
    night that did not fail: ``propose``, ``promote`` and ``monitor``. Each is
    called with the budget seconds left and its answer is recorded in the tick
    report and journal. The stage name is written to the state file before the
    call, so a crash inside one is visible as a crashed stage on the next tick;
    every stage is idempotent (write-once proposals, a resumable promoter,
    a monitor that only advances its own counter), so the retry is safe.
    """
    root = ensure_root(root or loop_root())
    moment = now or datetime.datetime.now()
    at = moment.isoformat(timespec="seconds")
    quiet_window = parse_quiet(quiet) if isinstance(quiet, str) else quiet
    run_night = nightly_run or nightly.run
    stages = stages or {}
    lock = _Lock(root)
    report = {"schema": SCHEMA_VERSION, "at": at, "root": root,
              "action": "skipped", "reason": "", "exit": EXIT_RAN,
              "seconds": 0.0}

    def journal(report):
        stages = report.get("stages") or {}
        row = {"schema": SCHEMA_VERSION, "at": at, "pid": os.getpid(),
               "action": report["action"], "reason": report.get("reason"),
               "exit": report.get("exit"), "seconds": report.get("seconds"),
               "budget_seconds": budget,
               "stages": {name: ((rep or {}).get("action")
                                 or (rep or {}).get("error")
                                 or (rep or {}).get("skipped"))
                          for name, rep in stages.items()} or None}
        append_jsonl(_journal_path(root), [row])

    if not lock.acquire():
        # Another tick owns this root. Not an error: a supervisor calling
        # every minute must not stack nights.
        report.update(reason="locked", detail="another tick holds %s"
                      % os.path.join(root, LOCK_NAME))
        journal(report)
        return report
    try:
        state = load_state(root)
        if state.get("stopped"):
            report.update(action="stopped", exit=EXIT_STOPPED,
                          reason="stopped after %d consecutive failures"
                                 % int(state.get("consecutive_failures") or 0),
                          consecutive_failures=int(
                              state.get("consecutive_failures") or 0))
            journal(report)
            return report
        if state.get("running"):
            # We hold the lock, so the pid that set this is gone: a crash,
            # not a live night. Count it and clear the marker so the night
            # is retried now instead of after a full interval.
            state["consecutive_failures"] = \
                int(state.get("consecutive_failures") or 0) + 1
            state["running"] = False
            state["pid"] = None
            state["last_start"] = None
            state["last_crash_at"] = at
            report["stage_crashed"] = state.get("stage")
            state["stage"] = None
            if state["consecutive_failures"] >= max_failures:
                state["stopped"] = True
            save_state(root, state)
            report["crash_recovered"] = True
            if state.get("stopped"):
                report.update(action="stopped", exit=EXIT_STOPPED,
                              reason="stopped after %d consecutive failures"
                                     % state["consecutive_failures"])
                journal(report)
                return report
        if in_quiet(quiet_window, moment):
            state["last_skip"] = "quiet"
            save_state(root, state)
            report.update(reason="quiet",
                          detail="inside the quiet window at %s" % at)
            journal(report)
            return report
        if not _due(state, moment, interval):
            state["last_skip"] = "not_due"
            save_state(root, state)
            report.update(reason="not_due",
                          detail="last attempt %s, interval %ss"
                                 % (state.get("last_start"), interval))
            journal(report)
            return report

        started = time.monotonic()
        state.update(running=True, pid=os.getpid(), last_start=at,
                     last_skip=None)
        save_state(root, state)
        try:
            code, night = run_night(root, budget, None, capture or None,
                                   None, None, None, None, salt, epoch,
                                   False, backend)
        except Exception as exc:        # noqa: BLE001 - recorded, not raised
            code, night = 2, {"error": "%s: %s" % (type(exc).__name__, exc)}
        seconds = round(time.monotonic() - started, 3)
        state = load_state(root)
        state.update(running=False, pid=None, last_end=at, last_exit=code,
                     runs=int(state.get("runs") or 0) + 1)
        # The night is over; the extra stages share what the budget has left.
        # They run only after a night that did not fail (a veto would spend
        # the rest of the budget on a broken input), and never after a stop.
        stage_reports = {}
        left = max(0.0, budget - seconds)
        if code in (0, 3) and stages and not state.get("stopped"):
            for name in ("propose", "promote", "monitor"):
                fn = stages.get(name)
                if fn is None:
                    continue
                if left <= 0:
                    stage_reports[name] = {"skipped": "budget"}
                    continue
                state["stage"] = name
                save_state(root, state)
                stage_started = time.monotonic()
                try:
                    stage_reports[name] = fn(left)
                except Exception as exc:   # noqa: BLE001 - recorded, not raised
                    stage_reports[name] = {
                        "error": "%s: %s" % (type(exc).__name__, exc)}
                left = max(0.0, left - (time.monotonic() - stage_started))
            state["stage"] = None
            state["last_stages"] = {name: (rep or {}).get("action")
                                    or (rep or {}).get("error")
                                    or (rep or {}).get("skipped")
                                    for name, rep in stage_reports.items()}
        if code == 0:
            state["consecutive_failures"] = 0
        elif code == 3:
            # A budget hit is a partial night, not a failed one: the loop says
            # so itself with a distinct exit. It does not reset the counter
            # (nothing succeeded) and it does not advance it (nothing broke).
            state["partial"] = int(state.get("partial") or 0) + 1
        else:
            state["consecutive_failures"] = \
                int(state.get("consecutive_failures") or 0) + 1
            if state["consecutive_failures"] >= max_failures:
                state["stopped"] = True
        save_state(root, state)
        report.update(action="ran", exit=code, seconds=seconds,
                      reason=("pass" if code == 0 else
                              ("budget" if code == 3 else "night failed")),
                      consecutive_failures=state["consecutive_failures"],
                      stopped=bool(state.get("stopped")),
                      phases=(night or {}).get("phases"),
                      skipped_phases=(night or {}).get("skipped"),
                      stages=stage_reports)
        journal(report)
        return report
    finally:
        lock.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--capture", default=os.environ.get("REBAR_CAPTURE", ""))
    ap.add_argument("--backend", default="")
    ap.add_argument("--interval-seconds", type=float, default=86400)
    ap.add_argument("--quiet", default="")
    ap.add_argument("--budget-seconds", type=float, default=7200)
    ap.add_argument("--max-failures", type=int, default=3)
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--salt", default=os.environ.get("REBAR_LOOP_SALT", ""))
    ap.add_argument("--now", default="", help="ISO-8601, for tests")
    ap.add_argument("--autonomy", action="store_true",
                    help="after the night, propose a candidate, promote it "
                         "through the gate and monitor what was promoted")
    ap.add_argument("--propose", action="store_true")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--auto-promote", action="store_true", default=None,
                    help="promote a candidate whose gate passed without "
                         "waiting for a person (the decision is still recorded)")
    ap.add_argument("--worker", default=os.environ.get(
        "REBAR_LOOP_WORKER", "training.loop_workers:semantic_head_worker"))
    ap.add_argument("--baseline", default="")
    ap.add_argument("--gate-config", default="")
    ap.add_argument("--stage-budget", type=float, default=600,
                    help="cap for each post-night stage, in seconds")
    args = ap.parse_args(argv)
    backend, error = load_backend(args.backend)
    if error:
        print(json.dumps({"error": error}))
        return 2
    try:
        now = _parse_now(args.now)
        quiet = parse_quiet(args.quiet)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    root = args.root or loop_root()
    stages = {}
    want = {"propose": args.propose or args.autonomy,
            "promote": args.promote or args.autonomy,
            "monitor": args.monitor or args.autonomy}
    stamp = now.timestamp()
    if want["propose"]:
        from loop_propose import propose
        gate_config = read_json(args.gate_config) if args.gate_config else {}
        stages["propose"] = (
            lambda left: propose(root, args.epoch, None, args.worker,
                                 args.baseline, min(left, args.stage_budget),
                                 gate_config, now=stamp))
    if want["promote"]:
        from loop_promote import promote
        stages["promote"] = (
            lambda left: promote(root, None, min(left, args.stage_budget),
                                 args.auto_promote, now=stamp))
    if want["monitor"]:
        from loop_promote import monitor
        stages["monitor"] = lambda left: monitor(root, now=stamp)
    report = tick(root, args.capture, backend,
                  args.interval_seconds, quiet, args.budget_seconds,
                  args.max_failures, now, args.epoch, args.salt,
                  stages=stages)
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    if report["action"] == "stopped":
        return EXIT_STOPPED
    if report["action"] == "ran":
        # The night's own exit (0 pass, 1 veto, 2 unreadable, 3 budget) is
        # what a supervisor should see; a skip is a clean 0.
        return int(report.get("exit") or 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
