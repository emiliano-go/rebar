#!/usr/bin/env python3
"""`rebar check` resolves its journal before it clears the capture env.

Regression for a one-line ordering bug: cmd_check popped REBAR_CAPTURE first
and then read `args.journal or None`, so the documented default ("journal path,
defaults to REBAR_CAPTURE") was always empty and the moments gate found zero
moments on a machine that was capturing. The clear itself must stay: a check's
replays are not turns and must not be captured. The controller is faked here,
so this pins the resolution and the ordering, not the engine.
"""
import argparse
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_cli as CLI  # noqa: E402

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


SEEN = {}


class FakeCtl:
    def __init__(self, user=None, data=None):
        SEEN["user"] = user
        SEEN["data"] = data

    def moment_set(self, journal=None, limit=None, per_text=None):
        SEEN["journal"] = journal
        SEEN["capture_during_check"] = os.environ.get("REBAR_CAPTURE")
        return []


class FakeEngine:
    ToolCtl = FakeCtl


def run_check(journal=""):
    CLI._engine = lambda: FakeEngine
    CLI.data_root = lambda: "/tmp/fake-rebar-root"
    args = argparse.Namespace(user="alice", journal=journal, limit=None,
                              per_text=None)
    with contextlib.redirect_stdout(io.StringIO()):
        return CLI.cmd_check(args)


def main():
    os.environ["REBAR_CAPTURE"] = "/tmp/live-capture.jsonl"
    code = run_check()
    check("the check exits 0 with no moments", code == 0, code)
    check("REBAR_CAPTURE is the default journal",
          SEEN.get("journal") == "/tmp/live-capture.jsonl", SEEN)
    check("capture is cleared before the replays",
          SEEN.get("capture_during_check") is None, SEEN)
    check("the controller is built from the data root",
          SEEN.get("data") == "/tmp/fake-rebar-root", SEEN)

    os.environ["REBAR_CAPTURE"] = "/tmp/live-capture.jsonl"
    run_check("/tmp/explicit.jsonl")
    check("an explicit --journal wins over the env",
          SEEN.get("journal") == "/tmp/explicit.jsonl", SEEN)

    os.environ.pop("REBAR_CAPTURE", None)
    run_check()
    check("with neither, the journal is unset rather than a stale path",
          SEEN.get("journal") is None, SEEN)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
