#!/usr/bin/env python3
"""One-shot standing-jobs tick - for a systemd user timer.

Runs every due job once, prints the run records as JSON, exits. Pairs with
a user unit + timer (e.g. OnCalendar=*:*:0/1); the rebar_api server also
runs its own internal tick, so this CLI is for deployments that prefer
the timer, or for a manual sweep. Honors the same env as rebar_api:
REBAR_DATA_ROOT, REBAR_CHAT_USER, REBAR_TOTEM, REBAR_TOTEM_PROJECT."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

import rebartools.tool_ctl as tool_ctl  # noqa: E402


def main():
    ctl = tool_ctl.ToolCtl(
        user=os.environ.get("REBAR_CHAT_USER", "default"),
        data=os.environ.get("REBAR_DATA_ROOT")
        or os.path.join(HERE, "tool_data"))
    runs = ctl.run_due_jobs()
    print(json.dumps(runs))
    bad = [r for r in runs.get("runs", []) if r.get("status") == "failed"]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
