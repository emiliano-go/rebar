"""Run the loop parity cases through the production big-loop turn and record or check replies.

    python tests/parity/run_parity.py --write OUT.json   # record expected replies
    python tests/parity/run_parity.py --check EXPECTED.json  # compare, exit 1 on any diff

Every group runs in its own session on a fresh, empty data directory, so no
state leaks between groups. Only the fields listed in KEEP are recorded: timings,
ids and trace blobs are volatile and left out.
"""
import argparse
import json
import os
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "tool_system"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_LEARN", "0")
os.environ.setdefault("REBAR_SCHEDULE", "0")
os.environ.setdefault("REBAR_AUTO_WEB", "0")
# Parity is about the reply our own stages produce, not about what the live
# web happens to return. Route search to a dead local port so the web paths
# fail the same way on every run and do not add network flakiness.
os.environ["REBAR_SEARCH_URLS"] = "http://127.0.0.1:9"
os.environ["REBAR_SEARCH_TIMEOUT"] = "0.2"

from loop_cases import GROUPS, total  # noqa: E402

KEEP = ("status", "tool", "reason", "reply", "text", "question", "note", "stdout", "action")


def _clean(result):
    if not isinstance(result, dict):
        return {"non_dict": repr(result)}
    return {k: result[k] for k in KEEP if k in result and result[k] is not None}


def run_all():
    from api_big_loop import turn
    from engine_inproc import ToolCtl
    from organ.graph.trace import NULL_TURN
    out = []
    for group, items in GROUPS:
        data = tempfile.mkdtemp(prefix="parity-%s-" % group)
        os.environ["REBAR_DATA_ROOT"] = data
        ctl = ToolCtl(user="parity", data=data)
        for text in items:
            try:
                reply = turn({"messages": [{"role": "user", "content": text}]},
                             ctl, "parity", NULL_TURN, None, chat=group)
                rec = _clean(reply.get("result"))
            except Exception as exc:  # recorded as expected: extraction must keep it
                rec = {"raised": type(exc).__name__, "message": str(exc)[:300]}
            out.append({"group": group, "text": text, **rec})
    return out


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write")
    mode.add_argument("--check")
    args = ap.parse_args()
    got = run_all()
    assert len(got) == total() >= 200, (len(got), total())
    if args.write:
        with open(args.write, "w", encoding="utf-8") as fh:
            json.dump(got, fh, ensure_ascii=False, indent=1, sort_keys=True)
            fh.write("\n")
        print("wrote %d expected replies to %s" % (len(got), args.write))
        return 0
    with open(args.check, encoding="utf-8") as fh:
        want = json.load(fh)
    diffs = [(w, g) for w, g in zip(want, got) if w != g]
    if len(want) != len(got):
        print("count differs: expected %d got %d" % (len(want), len(got)))
    for w, g in diffs[:50]:
        print("DIFF %s %r\n  want %s\n  got  %s" % (w["group"], w["text"], w, g))
    print("%d/%d replies match" % (len(got) - len(diffs), len(want)))
    return 0 if not diffs and len(want) == len(got) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
