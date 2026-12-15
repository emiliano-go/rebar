"""End-to-end long-request suite through the real ToolCtl.handle().

Builds the same deterministic four length buckets as long_eval.py, wraps the
held-out val singles, and runs each wrapped request through a fresh seeded
ToolCtl (the real rules + reasoning + replay path). The expected result is
obtained by handling the canonical tail itself on another fresh ToolCtl; the
signature covers the whole response minus volatile ids/timestamps (status,
tool, action, records, changes, query payloads), and a pending_confirm turn
also compares the follow-up "wait" response. Items whose canonical handling
abstains are reported as unscored instead of counting an abstain as a hit.
The output JSON records the per-bucket size, checkpoint, relevant env and
git commit so ON/OFF runs are attributable.

Prints per-bucket end-to-end success and writes JSON when LONG_E2E_OUT is set.
Run with REBAR_REASON=1 and the same decoder env as serving; use
REBAR_SINGLE_TAIL=0 for the before-fix comparison.
"""
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime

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
    "created_at", "updated_at", "confidence", "latency_ms", "elapsed_ms",
    # Diagnostic only: the repair path records why it answered, while the
    # canonical control answers through rules.  The user-facing action and
    # record are what this end-to-end suite compares.
    "fallback_trace", "proposed_by", "original",
})


def fresh_ctl(tag):
    root = os.path.join(ROOTDIR, tag)
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        with open(os.path.join(user, fn), "w") as fh:
            json.dump(recs, fh)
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
                    with open(p, "w") as fh:
                        json.dump([], fh)
    raise RuntimeError("registry still invalid after seeding")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()
                if k not in IGNORE}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def signature(r):
    return json.dumps(_clean(r), sort_keys=True, default=str)


def run(text, tag):
    ctl = fresh_ctl(tag)
    r = ctl.handle(text)
    follow = None
    if r.get("status") == "pending_confirm":
        follow = ctl.handle("wait")
    sig = (signature(r), signature(follow))
    return sig, r.get("status"), r.get("tool"), r.get("action")


def _git_head():
    try:
        out = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def main():
    if os.environ.get("REBAR_REASON") != "1" \
            or os.environ.get("REBAR_DECODER") != "1":
        print("long_e2e: set REBAR_REASON=1 and REBAR_DECODER=1 "
              "(the suite measures the reason/decoder path)", file=sys.stderr)
        return 2
    if not os.path.exists("/tmp/reason_intent/val.jsonl"):
        print("long_e2e: missing /tmp/reason_intent/val.jsonl",
              file=sys.stderr)
        return 2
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
        scored = 0
        skipped = 0
        detail = []
        for i, (wrapped, canon) in enumerate(items):
            gsig, gst, gtool, gact = run(canon, "gold_%s_%d" % (b, i))
            get, st, tool, act = run(wrapped, "got_%s_%d" % (b, i))
            if gst in ("abstain", None, "error"):
                skipped += 1
                detail.append({
                    "input": wrapped, "canonical": canon, "ok": None,
                    "skipped": "gold_%s" % gst,
                    "got": {"status": st, "tool": tool, "action": act},
                    "expected": {"status": gst, "tool": gtool,
                                 "action": gact},
                })
                continue
            scored += 1
            hit = get == gsig
            ok += hit
            detail.append({
                "input": wrapped, "canonical": canon, "ok": hit,
                "got": {"status": st, "tool": tool, "action": act},
                "expected": {"status": gst, "tool": gtool, "action": gact},
            })
        summary[b] = {"ok": ok, "n": len(items), "scored": scored,
                      "gold_abstain": skipped}
        all_rows.extend(detail)
        print("bucket %s: %d/%d end-to-end (%d unscored: gold abstain)"
              % (b, ok, scored, skipped), flush=True)
        for d in detail:
            if d.get("ok") is None:
                print("  SKIP gold-%-8s %s" % (d.get("skipped"),
                                               d["input"][:56]), flush=True)
                continue
            if not d["ok"]:
                print("  MISS %-14s %-12s -> %s (expected %s)"
                      % (d["got"]["status"], d["got"]["tool"] or "-",
                         d["input"][:56], d["expected"]), flush=True)
    meta = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_head(),
        "per_bucket": per_bucket,
        "checkpoint": os.environ.get("REBAR_INTENT_CKPT", ""),
        "env": {k: os.environ.get(k, "") for k in (
            "REBAR_REASON", "REBAR_DECODER", "REBAR_CONSTRAIN",
            "REBAR_DECODER_MAX_TEXT", "REBAR_SINGLE_TAIL", "REBAR_WINDOW",
            "REBAR_REASON_SAMPLES")},
    }
    out = {"summary": summary, "rows": all_rows,
           "single_tail": os.environ.get("REBAR_SINGLE_TAIL", "1"),
           "meta": meta}
    dest = os.environ.get("LONG_E2E_OUT")
    if dest:
        with open(dest, "w") as fh:
            json.dump(out, fh, indent=1)
    print("TOTAL end-to-end: %d/%d" % (
        sum(v["ok"] for v in summary.values()),
        sum(v["scored"] for v in summary.values())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
