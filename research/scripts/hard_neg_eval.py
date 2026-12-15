"""Run the held-out hard-negative eval slice through ToolCtl.handle().

Reads eval.jsonl produced by hard_neg.py ({text,target,family,separator,
shape,bucket}). Runs each text on a fresh seeded ToolCtl and compares its
signature with handling the canonical target tail on another fresh ToolCtl;
N-family (no-intent) items pass only when the doorman abstains. Emits per-item
JSON with metadata so paired_eval.py can join on input/id and slice by
family/separator/shape/bucket.

Metrics per slice: hit rate, S split rate (single request producing >1 record
or >1 plan step), C completion (hit), N false split (non-abstain), Wilson CIs.

Usage: python research/scripts/hard_neg_eval.py [limit]
Env: HARDNEG_OUT (json path), HARDNEG_SRC, REBAR_REASON=1, REBAR_DECODER=1.
"""
import json
import os
import re
import shutil
import sys
from datetime import datetime
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)
import torch  # noqa: E402,F401
import paraphrase_battery as PB  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402
try:
    from paired_eval import wilson
except Exception:
    def wilson(k, n):
        return (float("nan"), float("nan"))

SRC = os.environ.get("HARDNEG_SRC", "/tmp/reason_hardneg/eval.jsonl")
ROOTDIR = "/tmp/rebar_suites/hard_neg_eval"
IGNORE = frozenset({
    "id", "valid_from", "valid_to", "created", "updated", "timestamp",
    "created_at", "updated_at", "confidence", "latency_ms", "elapsed_ms",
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
            missing = re.findall(r"archive file '([^']+)'", str(exc))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    with open(p, "w") as fh:
                        json.dump([], fh)
    raise RuntimeError("hard_neg_eval: registry still invalid")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if k not in IGNORE}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def signature(r):
    return json.dumps(_clean(r), sort_keys=True, default=str)


def tail_of(target):
    if target == "none":
        return "none"
    if " >> " in target:
        return target.rsplit(" >> ", 1)[1].strip()
    return target


_ACTION_RULES = (
    (re.compile(r"^add .+ to my shopping list$"), "shopping", "create"),
    (re.compile(r"^what is on my shopping list$"), "shopping", "query"),
    (re.compile(r"^mark .+ as bought$"), "shopping", "edit"),
    (re.compile(r"^remove .+ from my shopping list$"), "shopping",
     "delete"),
    (re.compile(r"^i spent .+ dollars on .+$"), "expenses", "create"),
    (re.compile(r"^how much did i spend$"), "expenses", "query"),
    (re.compile(r"^how much did i spend on .+$"), "expenses", "query"),
    (re.compile(r"^schedule a meeting with .+$"), "meetings", "create"),
    (re.compile(r"^what meetings do i have$"), "meetings", "query"),
    (re.compile(r"^log my .+ dose at .+$"), "meds", "create"),
    (re.compile(r"^what meds did i take$"), "meds", "query"),
    (re.compile(r"^add .+ to my reading list$"), "books", "create"),
    (re.compile(r"^what books am i reading$"), "books", "query"),
    (re.compile(r"^remember that my .+ is .+$"), "facts", "create"),
)


def expected_actions(tail):
    """Map canonical tail clause(s) to intended (tool, action) pairs."""
    out = []
    if tail == "none":
        return out
    for clause in tail.split(" and "):
        for rx, tool, action in _ACTION_RULES:
            if rx.match(clause.strip()):
                out.append((tool, action))
                break
    return out


def _rec_count(r):
    if not isinstance(r, dict):
        return 0
    parts = r.get("parts") or []
    if parts:
        return sum(_rec_count(p) for p in parts)
    recs = r.get("records") or []
    if recs:
        return len(recs)
    if isinstance(r.get("record"), dict):
        return 1
    return 0


def run(text, tag):
    ctl = fresh_ctl(tag)
    r = ctl.handle(text)
    follow = None
    if r.get("status") == "pending_confirm":
        follow = ctl.handle("wait")
    sig = (signature(r), signature(follow))
    plan = r.get("plan") if isinstance(r.get("plan"), list) else []
    acts = []

    def collect(resp):
        if not isinstance(resp, dict):
            return
        if resp.get("tool") and resp.get("action") \
                and resp.get("status") in ("done", "pending_confirm",
                                           "partial"):
            acts.append((resp["tool"], resp["action"]))
        for p in resp.get("parts") or []:
            collect(p)

    collect(r)
    return (sig, r.get("status"), _rec_count(r), len(plan),
            r.get("tool"), r.get("action"), acts)


def main():
    if os.environ.get("REBAR_REASON") != "1" \
            or os.environ.get("REBAR_DECODER") != "1":
        print("hard_neg_eval: set REBAR_REASON=1 and REBAR_DECODER=1",
              file=sys.stderr)
        return 2
    if not os.path.exists(SRC):
        print("hard_neg_eval: missing %s" % SRC, file=sys.stderr)
        return 2
    with open(SRC) as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    if len(sys.argv) > 1:
        items = items[:int(sys.argv[1])]
    rows = []
    for i, it in enumerate(items):
        fam = it.get("family", "?")
        shape = it.get("shape", "single")
        target = it["target"]
        tail = tail_of(target)
        gsig, gst, gc, gp, gt, ga, gacts = run(tail, "gold_%d" % i)
        sig, st, rc, pl, tool, action, acts = run(it["text"], "got_%d" % i)
        exp_acts = expected_actions(tail)
        if fam.startswith("N"):
            hit = st == "abstain"
            false_split = st != "abstain"
            completed = False
        else:
            hit = (sig == gsig) and gst not in ("abstain", None)
            false_split = False
            completed = (bool(exp_acts) and st not in ("abstain", None)
                         and all(a in acts for a in exp_acts))
        split = (rc > 1 or pl > 1 or st in ("plan_repair",))
        rows.append({
            "id": "%s_%d" % (fam, i), "input": it["text"],
            "text": it["text"], "target": target, "tail": tail,
            "family": fam, "separator": it.get("separator", ""),
            "shape": shape, "bucket": it.get("bucket", "short"),
            "ok": bool(hit), "hit": bool(hit),
            "split": bool(split), "false_split": bool(false_split),
            "status": st, "tool": tool, "action": action,
            "records": rc, "plan_steps": pl,
            "expected_status": gst,
            "actions": acts, "gold_actions": exp_acts,
            "gold_response_actions": gacts,
            "completed": bool(completed),
        })
        if (i + 1) % 20 == 0:
            print("hard_neg_eval: %d/%d" % (i + 1, len(items)),
                  flush=True)

    def slice_stats(sub):
        n = len(sub)
        hits = sum(1 for r in sub if r["hit"])
        s = [r for r in sub if r["family"].startswith("S")]
        c = [r for r in sub if r["family"].startswith("C")]
        nn = [r for r in sub if r["family"].startswith("N")]
        d = {
            "n": n, "hits": hits, "rate": hits / n if n else 0.0,
            "wilson": wilson(hits, n) if n else (float("nan"),
                                                  float("nan")),
        }
        if s:
            sp = sum(1 for r in s if r["split"])
            d["S_split_rate"] = sp / len(s)
            d["S_hit_rate"] = sum(1 for r in s if r["hit"]) / len(s)
            d["S_n"] = len(s)
        if c:
            d["C_completion"] = sum(1 for r in c
                                    if r.get("completed")) / len(c)
            d["C_n"] = len(c)
        if nn:
            fs = sum(1 for r in nn if r["false_split"])
            d["N_false_split"] = fs / len(nn)
            d["N_n"] = len(nn)
        return d

    groups = {}
    for field in ("family", "separator", "shape", "bucket"):
        buckets = defaultdict(list)
        for r in rows:
            buckets[str(r.get(field, ""))].append(r)
        groups[field] = {k: slice_stats(v) for k, v in sorted(buckets.items())}
    meta = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "src": os.path.abspath(SRC),
        "checkpoint": os.environ.get("REBAR_INTENT_CKPT", ""),
        "env": {k: os.environ.get(k, "") for k in (
            "REBAR_REASON", "REBAR_DECODER", "REBAR_CONSTRAIN",
            "REBAR_CONSTRAIN_TAIL", "REBAR_CLAUSE_GUARD",
            "REBAR_CLAUSE_SPLIT", "REBAR_SINGLE_TAIL",
            "REBAR_DECODER_MAX_TEXT", "REBAR_WINDOW")},
    }
    out = {"summary": slice_stats(rows), "groups": groups, "rows": rows,
           "meta": meta}
    print("hard_neg_eval: n=%d hit=%d/%d rate=%.3f"
          % (len(rows), sum(r["hit"] for r in rows), len(rows),
             out["summary"]["rate"]))
    for k in ("family", "separator"):
        for v, s in groups[k].items():
            print("  %-8s %-12s n=%d hit=%.2f" % (
                k, v, s["n"], s["rate"]))
    dest = os.environ.get("HARDNEG_OUT")
    if dest:
        with open(dest, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
