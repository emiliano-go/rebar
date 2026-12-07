"""Verify §98: what a draft buys, and why nothing available here buys the goal.

The claim is that speculative decoding cannot reach 2,000 B/s on this checkpoint
without a trained draft, because the drafts that need no second checkpoint accept
only the byte that is free. Three things have to hold for that to be a result and
not a mis-accounted loop:

  * every rollout emits exactly the bytes serial greedy decoding emits, so the
    rate is a rate for the same output;
  * the oracle draft accepts all k bytes, which is the harness checking itself:
    if the true stream is not fully accepted, the acceptance rule is wrong and
    every other row is noise;
  * the accepted count is the accounting, not accepted-plus-one. The correction
    byte is re-fed next round, and counting it twice would inflate every rate in
    the log by (a+1)/a while leaving every other check green.

The last part reads the sweep log and the report so the two cannot drift.
"""
import json
import os
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REPO = os.path.dirname(REBAR)
RUNS = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)
os.environ.setdefault("REBAR_DEV", "cuda")

import xspec

fails = []
n = 0

K = (8, 16, 32, 64)
HEADS = ("random", "file:xcode.py")
CALLS = {"self": 2}          # one warm call, then the verify


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def read(k):
    path = f"{RUNS}/spec_k{k}.out"
    check(os.path.exists(path), f"missing sweep log {path}")
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.startswith("{")]


def arithmetic(rows, k):
    """emitted = sum(accepted) + 1, and mean_E is that over the rounds."""
    for r in rows:
        tag = f"k={k} {r['engine']} {r['head']} {r['strat']}"
        hist = {int(a): c for a, c in r["acc_hist"].items()}
        check(sum(hist.values()) == r["calls"],
              f"{tag}: acc_hist sums to {sum(hist.values())}, calls says {r['calls']}")
        want = sum(a * c for a, c in hist.items()) + 1
        check(r["emitted"] == want,
              f"{tag}: emitted {r['emitted']} but sum(accepted)+1 is {want}; the loop "
              f"is counting the re-fed correction byte twice")
        check(abs(r["mean_E"] - r["emitted"] / r["calls"]) < 1e-3,
              f"{tag}: mean_E {r['mean_E']} is not emitted/calls")
        # sec is not logged, so the loop's own per-call cost is recovered from the
        # rate it reports, against the steady call that was timed on its own.
        r["implied_ms"] = 1e3 * r["emitted"] / (r["Bps"] * r["calls"] * CALLS.get(r["strat"], 1))


def invariants(rows, k):
    for r in rows:
        tag = f"k={k} {r['engine']} {r['head']} {r['strat']}"
        check(r["exact"], f"{tag} emits bytes that differ from serial greedy decoding")
        check(r["min_acc"] >= 1,
              f"{tag} rejected the free first byte, which the model itself proposed")
        if r["strat"] == "oracle":
            check(r["min_acc"] == k and r["max_acc"] == k,
                  f"{tag} accepted {r['min_acc']}..{r['max_acc']} of {k}: the true stream "
                  f"was not fully accepted, so the acceptance rule is wrong")
        if r["strat"] == "self":
            check(r["min_acc"] >= 2,
                  f"{tag} accepted {r['min_acc']}, but the warm call's first row is the "
                  f"row the verify recomputes")


def main():
    rows = {k: read(k) for k in K}

    for k, ev in rows.items():
        loaded = [e for e in ev if e.get("event") == "loaded"]
        check(len(loaded) == 1, f"k={k} log has {len(loaded)} loaded rows")
        if loaded:
            check(loaded[0]["k"] == k,
                  f"k={k} log was written by a process running k={loaded[0]['k']}")
            check(loaded[0]["params"] == 8541952,
                  f"k={k} log loaded {loaded[0]['params']} params, not the lean checkpoint")
            check(loaded[0].get("keep") == 128 + 64 + k,
                  f"k={k} ran with {loaded[0].get('keep')} carried keys, and a round needs "
                  f"the {128 + 64}-row visible window plus its own width")
        check(not [e for e in ev if e.get("event") == "MISMATCH"],
              f"k={k} log contains a MISMATCH line")
        ro = [e for e in ev if e.get("event") == "rollout"]
        check(len(ro) >= 2 * 5 * len(HEADS),
              f"k={k} has {len(ro)} rollout rows, expected {2 * 5 * len(HEADS)}")
        arithmetic(ro, k)
        invariants(ro, k)

    costs = {(e["engine"], e["head"], e["k"]): e
             for k in K for e in rows[k] if e.get("event") == "cost"}
    check(len(costs) == len(K) * 2 * len(HEADS),
          f"{len(costs)} cost rows, expected {len(K) * 2 * len(HEADS)}")
    for (eng, head, k), c in costs.items():
        check(c["call_ms"] > 0.5,
              f"{eng} k={k} call is {c['call_ms']} ms, too fast to be a forward")
        check(abs(c["ms_per_byte"] * k - c["call_ms"]) < 1e-2,
              f"{eng} k={k}: ms_per_byte does not equal call_ms/k")

    for eng in ("eager", "compiled"):
        ms = [c["call_ms"] for (e, _, _), c in costs.items() if e == eng]
        check(len(ms) == len(K) * len(HEADS),
              f"{eng} has {len(ms)} cost rows, expected one per width per head")
        check(max(ms) / min(ms) < 2.0,
              f"{eng} call cost runs {min(ms)}..{max(ms)} ms across widths 8..64: it does "
              f"scale with width, so section 98's flat-call premise is wrong")
    for head in HEADS:
        for k in K:
            e = costs.get(("eager", head, k))
            c = costs.get(("compiled", head, k))
            if e and c:
                check(c["call_ms"] < e["call_ms"],
                      f"{head} k={k}: compiled call {c['call_ms']} ms is not faster than "
                      f"eager {e['call_ms']} ms")

    def rollouts(eng, head, k, strat=None):
        return [r for r in rows[k] if r.get("event") == "rollout" and r["engine"] == eng
                and r["head"] == head and (strat is None or r["strat"] == strat)]

    for k in K:
        for eng in ("eager", "compiled"):
            c = costs.get((eng, "random", k))
            if not c:
                continue
            got = [r["implied_ms"] / c["call_ms"] for r in rollouts(eng, "random", k)]
            if eng == "eager":
                # chunk() splits a call at the 64-row band anchor, so a round costs
                # one dispatch or two and nothing else: the step is flat in width, and
                # a ratio outside [1, 2] would mean the loop pays for something the
                # timed call does not have.
                check(min(got) > 0.8,
                      f"eager k={k}: the loop paid {min(got):.2f} of the {c['call_ms']} ms "
                      f"call, less than one dispatch")
                check(max(got) < 2.4,
                      f"eager k={k}: the loop paid {max(got):.2f} dispatches per round, and "
                      f"chunk() splits into at most two")
                if k == 64:
                    check(max(got) > 1.7,
                          f"eager k=64: a round paid {max(got):.2f} calls, so the band "
                          f"split in section 98 is not happening")
            else:
                # The accepted count moves the carried slice width, and dynamo holds
                # one graph per width, so the loop pays more than the steady call.
                check(max(got) > 1.3,
                      f"compiled k={k}: the loop pays {max(got, default=0):.2f}x the steady "
                      f"call, so section 98's graph-churn finding is not in this log")

    c64 = costs.get(("compiled", "random", 64))
    check(c64 is not None, "no compiled cost row at width 64")
    need = 2000 * c64["call_ms"] / 1e3 if c64 else 0.0
    drafts = [r for k in K for r in rows[k]
              if r.get("event") == "rollout" and r["strat"] != "oracle"]
    check(drafts, "no non-oracle rollout in the sweep")
    best = max((r["Bps"] for r in drafts), default=0.0)
    check(need > 2.0,
          f"the goal needs only {need:.2f} accepted bytes per 64-wide call, which a "
          f"zero-training draft might already meet")
    got_acc = max((r["mean_E"] for r in drafts), default=0.0)
    check(got_acc < need,
          f"a zero-training draft already accepted {got_acc} per call, enough for the "
          f"goal: section 98's conclusion is wrong")

    m = xspec.load(f"{RUNS}/final_ts.pt", "cuda")
    head = xspec.head_bytes("random", "cuda", n=512)
    gt = xspec.greedy(m, head, 48, "cuda")
    o = xspec.rollout(xspec.Stepper, m, head, gt, 8, "oracle", 24, "cuda")
    check(o["exact"], "live oracle rollout does not reproduce serial greedy decoding")
    check(min(o["acc"]) == 8, f"live oracle accepted {min(o['acc'])} of 8")
    s = xspec.rollout(xspec.Stepper, m, head, gt, 8, "self", 24, "cuda")
    check(s["exact"], "live self rollout does not reproduce serial greedy decoding")
    check(min(s["acc"]) >= 2, f"live self accepted {min(s['acc'])}, expected at least 2")

    # The carry budget is part of the measurement, not a detail. A 64-wide round
    # drafts 64 rows and hands 63 of them back, so a 200-key buffer stops holding
    # the visible window and the loop quietly stops being the model.
    long_gt = xspec.greedy(m, head, 160, "cuda")
    tight = xspec.rollout(xspec.Stepper, m, head, long_gt, 64, "zeros", 128, "cuda", keep=200)
    check(not tight["exact"],
          "a 64-wide loop with 200 carried keys still reproduces greedy, so the report's "
          "carry-budget finding is not true")
    roomy = xspec.rollout(xspec.Stepper, m, head, long_gt, 64, "zeros", 128, "cuda", keep=256)
    check(roomy["exact"],
          "a 64-wide loop with 256 carried keys does not reproduce greedy either, so 256 "
          "is not the budget a round needs")

    text = open(os.path.join(REPO, "report.md")).read()
    check("### 98." in text, "report has no section 98 for this measurement")
    sec = text[text.index("### 98."):]
    check(best > 0, "no loop rate in the log")
    for want in (f"{best:,.0f}", f"{need:.1f}"):
        check(want in sec, f"section 98 does not quote {want} from the sweep")
    check("draft" in sec, "section 98 never names the draft it measures")
    check("oracle" in sec, "section 98 does not report the oracle row that checks the harness")


if __name__ == "__main__":
    main()
    if fails:
        print(f"verify_s98: {len(fails)} FAILED of {n}")
        for f in fails:
            print("  FAIL", f)
        raise SystemExit(1)
    print(f"verify_s98: all {n} checks pass")
