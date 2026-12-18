"""Does the repair arm help on the turns the doorman actually refuses?

The intent arm is not on the main path. `ToolCtl.handle()` answers from the
deterministic engine first, and `core_py/fallback.py` calls the decoder only
when that answer is an abstention in a repairable reason. So the "two-head
split" is already the architecture: the doorman is the main head, the arm is
the repair head. What was never measured is whether a *different* repair arm
does better on exactly those turns - every arm comparison so far ran the raw
decoder over whole validation sets, where most rows are already handled and
the arm is never consulted.

This harness measures the subset. Per row and per set:

  one pass with the arm enabled (REBAR_DECODER=1), which is the end-to-end
          path: proposal -> contract -> gates -> replay.
  the subset  rows whose trace records a doorman abstention for a reason the
          fallback accepts. Read from the trace, not the final status, so a
          repaired turn still counts as a refusal it had to repair.

It reports, over the subset only:
  proposed         the arm produced a proposal (read from fallback_trace)
  proposal_correct the proposal normalises to the row's target
  gate_rejected    a gate refused the proposal (copy gate, contract, confidence)
  accepted         a proposal survived the gates and the turn returned done
  false_repair     accepted but not correct - the number that costs trust
  latency          wall time of the handle call, p50/p95

The final `ask` is not a canonical answer - the doorman echoes the request in
it - so acceptance is read from the trace and the status, never from `ask`.

One process serves one arm: the checkpoint is read at load time from
REBAR_INTENT_CKPT, so comparing arms means running this once per arm and
reading the JSON reports side by side. The data root is per run and the
confirmation gate is drained after every pending result, exactly as the SNIPS
harness does, so no row inherits another row's pending turn.

    REBAR_INTENT_CKPT=/data/.../armC.pt \
      python repair_subset_bench.py --limit 300 --out /data/.../armC.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
for _p in (PARENT, os.path.join(PARENT, "tool_system"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.setdefault("REBAR_MCP_HOME", "/home/eclipse/Documents/GitHub/rebar-mcp")

SETS = {
    "val": "/data/ornith-byte/intent/val.jsonl",
    "val_oov": "/data/ornith-byte/intent/val_oov.jsonl",
    "val_oov_edit": "/data/ornith-byte/intent/val_oov_edit.jsonl",
    # The identity rows whose text is not in train.jsonl (36% of the file is).
    "val_identity": "/data/ornith-byte/intent/val_identity.jsonl",
}

# The reasons core_py/fallback.py lets through to the repairer. Kept in the
# same order and named here rather than imported, because importing the
# controller would pull the whole serving stack into a measurement script.
REPAIRABLE = ("no_tool", "no_action", "no_subject", "no_value",
              "action_not_allowed", "ambiguous", "unsupported_field")


def rows_of(path, limit):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def normalise(text):
    """The comparison form eval_intent uses, so a number here means the same."""
    sys.path.insert(0, HERE)
    from text_norm import normalise as _n
    return _n(text)


def is_refusal(result):
    """Whether the doorman refused this turn for a repairable reason.

    Read from the trace rather than the final status, because the arm may have
    repaired the turn: the question "was this a refusal" is about the doorman's
    verdict, and the final result is what the repair did with it. A row with no
    trace was answered by the doorman outright and is not in the subset.
    """
    for entry in result.get("fallback_trace") or []:
        if entry.get("step") == "doorman":
            return (entry.get("verdict") == "abstain"
                    and entry.get("reason") in REPAIRABLE)
    return False


def proposal_of(result):
    """The arm's proposal from the trace, or '' when none was recorded."""
    for entry in reversed(result.get("fallback_trace") or []):
        if entry.get("step") == "intent decoder" and entry.get("proposal"):
            return entry["proposal"]
    return ""


def canonical_of(result):
    """The canonical command the pipeline stands behind, pending included."""
    if result.get("ask"):
        return result["ask"]
    changes = result.get("changes") or {}
    if isinstance(changes, dict) and changes.get("ask"):
        return changes["ask"]
    return ""


def run_set(ctl, rows, arm):
    detail = []
    for row in rows:
        started = time.perf_counter()
        r = ctl.handle(row.get("text", ""))
        took = time.perf_counter() - started
        if not is_refusal(r):
            continue
        if r.get("status") == "pending_confirm":
            # the confirm gate is doctrine; the proposal is the measurement
            pending = dict(ctl.pending or {})
            r = dict(r)
            r["changes"] = pending.get("changes") or pending
            ctl.handle("wait")
        want = normalise(row.get("target"))
        prop = normalise(proposal_of(r)) if proposal_of(r) else ""
        trace = r.get("fallback_trace") or []
        # A gate that rejected the proposal says so in the trace. `ask` is
        # not the canonical answer - the doorman echoes the request in it -
        # so acceptance is read from the trace and the status, never the ask.
        rejected = [e for e in trace if "reject" in str(e.get("verdict", ""))]
        detail.append({
            "text": row.get("text", ""),
            "want": want,
            "proposal": prop,
            "status": r.get("status"),
            "reason": r.get("reason"),
            "tool": r.get("tool"),
            "action": r.get("action"),
            "ask": r.get("ask", ""),
            "gate_rejected": bool(rejected),
            "gate_verdicts": [e.get("verdict") for e in trace
                              if e.get("step") != "doorman"],
            "proposal_correct": bool(want) and prop == want,
            "accepted": bool(prop) and not rejected and r.get("status") in
                        ("done", "pending_confirm"),
            "seconds": round(took, 4),
        })
    secs = sorted(d["seconds"] for d in detail)
    proposed = [d for d in detail if d["proposal"]]
    accepted = [d for d in detail if d["accepted"]]
    return {
        "rows": len(rows),
        "subset": len(detail),
        "arm": arm,
        "proposed": len(proposed),
        "proposal_correct": sum(1 for d in proposed if d["proposal_correct"]),
        "gate_rejected": sum(1 for d in proposed if d["gate_rejected"]),
        "accepted": len(accepted),
        "accepted_correct": sum(1 for d in accepted if d["proposal_correct"]),
        "false_repair": sum(1 for d in accepted if not d["proposal_correct"]),
        "latency_p50": secs[len(secs) // 2],
        "latency_p95": secs[min(len(secs) - 1, int(0.95 * len(secs)))],
        "detail": detail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="rows per set, 0 all")
    ap.add_argument("--sets", default="val,val_oov,val_oov_edit")
    ap.add_argument("--data", default="/data/agent-work/tmp/repair_subset")
    ap.add_argument("--identity-path", default="",
                    help="score this file as val_identity: the full set is "
                         "36%% in train.jsonl, so pass the clean cut that "
                         "holdout_audit --out writes")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    # The decoder switch is read by the MCP server process, which inherits the
    # environment when it starts: toggling it in this process after the first
    # call changes nothing. So the whole run is decoder-on, and the doorman's
    # own verdict is read from each turn's trace.
    os.environ["REBAR_DECODER"] = "1"
    if a.identity_path:
        SETS["val_identity"] = a.identity_path
    import rebartools.tool_ctl as tool_ctl
    arm = os.path.basename(os.environ.get("REBAR_INTENT_CKPT") or "shipped")
    report = {"arm": arm, "ckpt": os.environ.get("REBAR_INTENT_CKPT", ""),
              "sets": {}}
    for name in a.sets.split(","):
        path = SETS[name]
        rows = rows_of(path, a.limit)
        # A fresh data root per set: the archive is state, and a create from
        # one set must not resolve a later set's ambiguous turn.
        root = os.path.join(a.data, name)
        ctl = tool_ctl.ToolCtl(user="repair", data=root)
        report["sets"][name] = run_set(ctl, rows, arm)
        s = report["sets"][name]
        print("%-12s rows %-4d subset %-4d proposed %-3d correct %-3d "
              "gate-rej %-3d accepted %-3d false %-3d p50 %.3fs p95 %.3fs"
              % (name, s["rows"], s.get("subset", 0), s.get("proposed", 0),
                 s.get("proposal_correct", 0), s.get("gate_rejected", 0),
                 s.get("accepted", 0), s.get("false_repair", 0),
                 s.get("latency_p50", 0.0), s.get("latency_p95", 0.0)),
              flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(report, open(a.out, "w"))
        print("wrote %s" % a.out)
    print("REPAIR-SUBSET-OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
