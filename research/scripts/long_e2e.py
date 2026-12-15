"""End-to-end long-request suite through the real ToolCtl.handle().

Builds the same deterministic four length buckets as long_eval.py, wraps the
held-out val singles, and runs each wrapped request through a fresh seeded
ToolCtl (the real rules + reasoning + replay path). The expected result is
obtained by handling the canonical tail itself on another fresh ToolCtl, so
the check covers status/tool/action and the record's meaningful fields.

Prints per-bucket end-to-end success and writes JSON when LONG_E2E_OUT is set.
Run with REBAR_REASON=1 and the same decoder env as serving; use
REBAR_SINGLE_TAIL=0 for the before-fix comparison.
"""
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)

import torch  # noqa: E402,F401
import paraphrase_battery as PB  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402
import long_eval as LE  # noqa: E402

ROOTDIR = "/tmp/rebar_suites/long_e2e"
IGNORE = frozenset({
    "id", "valid_from", "valid_to", "created", "updated", "timestamp",
    "created_at", "updated_at",
})


def fresh_ctl(tag):
    root = os.path.join(ROOTDIR, tag)
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    for _attempt in range(20):
        try:
            return ToolCtl(user="default", data=root)
        except ValueError as exc:
            import re
            missing = re.findall(r"archive file '([^']+)'", str(exc))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    json.dump([], open(p, "w"))
    raise RuntimeError("registry still invalid after seeding")


def signature(r):
    rec = r.get("record")
    if isinstance(rec, dict):
        rec = {k: v for k, v in rec.items() if k not in IGNORE}
    return (r.get("status"), r.get("tool"), r.get("action"), json.dumps(
        rec, sort_keys=True) if rec is not None else None)


def run(text, tag):
    ctl = fresh_ctl(tag)
    r = ctl.handle(text)
    if r.get("status") == "pending_confirm":
        ctl.handle("wait")
    return signature(r), r.get("status"), r.get("tool"), r.get("action")


def main():
    per_bucket = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    rows = [json.loads(l)
            for l in open("/tmp/reason_intent/val.jsonl")]
    singles = [r for r in rows
               if "step 1" not in r["target"] and r["target"] != "none"]
    rng = random.Random(42)
    summary = {}
    all_rows = []
    for b, lo, hi in LE.BUCKETS:
        items = []
        pool = list(singles)
        rng.shuffle(pool)
        for r in pool:
            if len(items) >= per_bucket:
                break
            t = LE.wrap(r["text"], rng, lo, hi)
            if t is None:
                continue
            items.append((t, r["target"].rsplit(" >> ", 1)[1].strip()))
        ok = 0
        detail = []
        for i, (wrapped, canon) in enumerate(items):
            gsig, gst, gtool, gact = run(canon, "gold_%s_%d" % (b, i))
            get, st, tool, act = run(wrapped, "got_%s_%d" % (b, i))
            hit = get == gsig
            ok += hit
            detail.append({
                "input": wrapped, "canonical": canon, "ok": hit,
                "got": {"status": st, "tool": tool, "action": act},
                "expected": {"status": gst, "tool": gtool, "action": gact},
            })
        summary[b] = {"ok": ok, "n": len(items)}
        all_rows.extend(detail)
        print("bucket %s: %d/%d end-to-end" % (b, ok, len(items)),
              flush=True)
        for d in detail:
            if not d["ok"]:
                print("  MISS %-14s %-12s -> %s (expected %s)"
                      % (d["got"]["status"], d["got"]["tool"] or "-",
                         d["input"][:56], d["expected"]), flush=True)
    out = {"summary": summary, "rows": all_rows,
           "single_tail": os.environ.get("REBAR_SINGLE_TAIL", "1")}
    dest = os.environ.get("LONG_E2E_OUT")
    if dest:
        json.dump(out, open(dest, "w"), indent=1)
    print("TOTAL end-to-end: %d/%d" % (
        sum(v["ok"] for v in summary.values()),
        sum(v["n"] for v in summary.values())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
