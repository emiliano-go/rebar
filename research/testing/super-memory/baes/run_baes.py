#!/usr/bin/env python3
"""Replay the LongMemEval memory trace through BAES and the static stack.

Groups
  multi-session   344 cases whose request holds >1 resident session
  single-session  156 cases whose request holds exactly 1 session

Regimes
  C=1   single-session regime (one request at a time)
  C=8   multi-session serving regime (8 concurrent requests share bands)

Fixed score: every policy admits the same evidence for a case (all of its
sessions are gold in the oracle split), so latency differences are scheduling,
not accuracy.

Usage: python3 run_baes.py [--json results.json]
"""
import argparse
import json
import statistics

import baes_model as B

C_WINDOW = 8
POLICIES = [B.STATIC, B.PACK, B.SPEC_GATE, B.KV_SHRINK, B.KV_OVERLAP,
            B.PACK_SPEC, B.BAES]
RESERVE_STATIC = 128       # ring sized for the 128-row serving batch


def replay(cases, policy, conc, pool, answer_tokens, alpha, reserve_static=RESERVE_STATIC):
    total = 0.0
    per_window = []
    info = []
    for i in range(0, len(cases), conc):
        window = cases[i:i + conc]
        t, meta = B.window_cost(window, policy, pool_bytes=pool, multi=conc > 1,
                                reserve_static=reserve_static,
                                answer_tokens=answer_tokens, alpha=alpha)
        total += t
        per_window.append(t)
        info.append(meta)
    return total, per_window, info


def summarize(cases, conc, policy, base_total, base_windows, pool, answer_tokens, alpha):
    total, windows, info = replay(cases, policy, conc, pool, answer_tokens, alpha)
    cuts = [1 - w / b for w, b in zip(windows, base_windows)]
    return {
        "policy": policy.name,
        "cases": len(cases),
        "windows": len(windows),
        "total_ms": total * 1e3,
        "mean_ms_per_request": total / max(1, len(cases)) * 1e3,
        "cut_vs_static": 1 - total / base_total if base_total else 0.0,
        "windows_ge_5pct": sum(c >= 0.05 for c in cuts) / max(1, len(cuts)),
        "worst_window_cut": min(cuts) if cuts else 0.0,
        "regressed_windows": sum(c < -0.01 for c in cuts),
    }, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="lme-trace.json")
    ap.add_argument("--json", default="results.json")
    args = ap.parse_args()
    cases = json.load(open(args.trace))
    multi = [c for c in cases if len(c["sessions"]) > 1]
    single = [c for c in cases if len(c["sessions"]) == 1]
    groups = [("multi-session", multi), ("single-session", single)]

    nominal = {"pool": 512 << 20, "answer_tokens": 64, "alpha": 0.52}
    out = {"nominal": nominal, "groups": {}, "predictions": {}, "grid": []}

    for gname, gcases in groups:
        out["groups"][gname] = {}
        for conc, rname in ((1, "C=1"), (C_WINDOW, "C=8")):
            base_total, base_windows, _ = replay(gcases, B.STATIC, conc, nominal["pool"],
                                                nominal["answer_tokens"], nominal["alpha"])
            rows = {}
            for pol in POLICIES:
                row, info = summarize(gcases, conc, pol, base_total, base_windows,
                                      nominal["pool"], nominal["answer_tokens"],
                                      nominal["alpha"])
                if pol is B.BAES:
                    row["actions"] = {
                        "regime": {r: sum(1 for m in info if m["regime"] == r)
                                   for r in ("weight-bound", "compute-bound",
                                             "kv-bound", "evidence-bound")},
                        "spec_on": sum(m["spec"] for m in info),
                        "prefetch_on": sum(m["prefetch"] for m in info),
                        "mean_l2_miss": statistics.mean(m["l2_miss"] for m in info),
                        "mean_evidence_miss": statistics.mean(m["evidence_miss"] for m in info),
                        "mean_reserve_rows": statistics.mean(m["reserve"] for m in info),
                        "mean_step_ms": statistics.mean(m["step_ms"] for m in info),
                    }
                rows[pol.name] = row
            out["groups"][gname][rname] = rows
            print("%-16s %-4s  %-18s %10s %8s %7s  %s" %
                  (gname, rname, "policy", "total ms", "ms/req", "cut", ">=5% windows"))
            for pol in POLICIES:
                r = rows[pol.name]
                print("%-16s %-4s  %-18s %10.1f %8.2f %6.1f%%  %5.0f%%  worst %6.1f%%  regressed %d" %
                      (gname, rname, pol.name, r["total_ms"], r["mean_ms_per_request"],
                       100 * r["cut_vs_static"], 100 * r["windows_ge_5pct"],
                       100 * r["worst_window_cut"], r["regressed_windows"]))
            print()

    # ---- falsifiable predictions ------------------------------------------
    mg = out["groups"]["multi-session"]["C=8"]
    sg = out["groups"]["single-session"]["C=1"]
    p1 = (mg["pack+spec-gate"]["total_ms"] < mg["pack"]["total_ms"]
          and mg["pack+spec-gate"]["total_ms"] < mg["spec-gate"]["total_ms"])
    out["predictions"]["P1_pack_plus_gate_beats_either"] = {
        "pass": p1,
        "pack_plus_gate_ms": mg["pack+spec-gate"]["total_ms"],
        "pack_ms": mg["pack"]["total_ms"],
        "spec_gate_ms": mg["spec-gate"]["total_ms"],
        "margin_vs_pack": 1 - mg["pack+spec-gate"]["total_ms"] / mg["pack"]["total_ms"],
        "margin_vs_spec_gate": 1 - mg["pack+spec-gate"]["total_ms"] / mg["spec-gate"]["total_ms"],
    }
    spec = {
        "rows_1": B.spec_speedup(1, 1),
        "rows_8_packed": B.spec_speedup(8, 8),
        "rows_128_packed": B.spec_speedup(128, 128),
    }
    out["predictions"]["P2_verify_substitute_after_packing"] = {
        "pass": spec["rows_8_packed"] <= 1.0 and spec["rows_128_packed"] <= 1.0
                and spec["rows_1"] > 1.0,
        "speedup": spec,
    }
    single_miss = B.l2_miss(1, statistics.mean(c["total_bytes"] for c in single))
    out["predictions"]["P3_prefetch_only_above_5pct_L2_miss"] = {
        "pass": single_miss == 0.0 and sg["baes"]["actions"]["prefetch_on"] == 0,
        "single_session_l2_miss": single_miss,
        "single_session_prefetch_on_windows": sg["baes"]["actions"]["prefetch_on"],
        "multi_session_mean_l2_miss": mg["baes"]["actions"]["mean_l2_miss"],
    }
    # prediction 4: with a tight pool, reserving for the 128-row batch exceeds
    # the whole pool, so no prefix page can stay resident.
    pool = nominal["pool"]
    static_reserve_mb = RESERVE_STATIC * B.KV_RING / 2**20
    rows = sum(len(c["sessions"]) for c in multi[:C_WINDOW])
    baes_reserve_mb = rows * B.KV_RING / 2**20
    _, static_miss = B.evidence_cost(sum(c["total_bytes"] for c in multi[:C_WINDOW]),
                                    RESERVE_STATIC, pool)
    _, baes_miss = B.evidence_cost(sum(c["total_bytes"] for c in multi[:C_WINDOW]),
                                  rows, pool)
    p4_cells = []
    for pool_mb in (128, 256, 512, 1024):
        _, sm = B.evidence_cost(sum(c["total_bytes"] for c in multi[:C_WINDOW]),
                                RESERVE_STATIC, pool_mb << 20)
        _, bm = B.evidence_cost(sum(c["total_bytes"] for c in multi[:C_WINDOW]),
                                rows, pool_mb << 20)
        p4_cells.append({"pool_mb": pool_mb, "static_miss": sm, "baes_miss": bm,
                         "collapse": static_reserve_mb > pool_mb and bm < sm})
    out["predictions"]["P4_over_reserved_KV_collapses"] = {
        "pass": any(c["collapse"] for c in p4_cells),
        "cells": p4_cells,
        "pool_mb": pool / 2**20,
        "static_reserve_mb": static_reserve_mb,
        "baes_reserve_mb": baes_reserve_mb,
        "static_evidence_miss": static_miss,
        "baes_evidence_miss": baes_miss,
    }
    # prediction 5 needs a retrieval pool with distractors: the oracle split
    # keeps every haystack session as a gold session, so marginal evidence
    # value cannot be estimated from it.
    out["predictions"]["P5_depth_frontier"] = {
        "pass": None,
        "tested": False,
        "reason": "oracle split has gold=all sessions (no distractors); needs a "
                  "distractor-bearing retrieval pool to estimate marginal value",
    }

    # ---- sensitivity grid ---------------------------------------------------
    for pool_mb in (128, 256, 512, 1024):
        for answer_tokens in (16, 64, 256):
            pool = pool_mb << 20
            cell = {"pool_mb": pool_mb, "answer_tokens": answer_tokens}
            for gname, gcases in groups:
                bt, bw, _ = replay(gcases, B.STATIC, C_WINDOW, pool, answer_tokens, 0.52)
                tt, _, _ = replay(gcases, B.BAES, C_WINDOW, pool, answer_tokens, 0.52)
                cell[gname + "_cut"] = 1 - tt / bt
            out["grid"].append(cell)

    # reserve-size sensitivity: how much of the cut depends on the static
    # stack sizing the ring for the serving batch rather than the rows in flight
    sens = []
    for reserve in (16, 64, 128):
        bt, _, _ = replay(multi, B.STATIC, C_WINDOW, nominal["pool"],
                          nominal["answer_tokens"], nominal["alpha"], reserve)
        tt, _, _ = replay(multi, B.BAES, C_WINDOW, nominal["pool"],
                          nominal["answer_tokens"], nominal["alpha"], reserve)
        sens.append({"reserve_rows": reserve, "static_ms": bt * 1e3,
                     "baes_ms": tt * 1e3, "cut": 1 - tt / bt})
    out["reserve_sensitivity"] = sens
    for c in sens:
        print("reserve %3d rows: static %9.1f ms  baes %9.1f ms  cut %5.1f%%" %
              (c["reserve_rows"], c["static_ms"], c["baes_ms"], 100 * c["cut"]))

    print("predictions")
    for k, v in out["predictions"].items():
        verdict = "PASS" if v["pass"] else ("FAIL" if v["pass"] is False else "NOT TESTED")
        print("  %-42s %s" % (k, verdict))
    ok = [c for c in out["grid"]
          if c["multi-session_cut"] >= 0.05 and c["single-session_cut"] >= 0]
    print("grid: %d/%d cells with multi-session cut >=5%% and no single-session regression"
          % (len(ok), len(out["grid"])))
    for c in out["grid"]:
        print("  pool %4d MB A=%3d  multi %6.1f%%  single %6.1f%%" %
              (c["pool_mb"], c["answer_tokens"],
               100 * c["multi-session_cut"], 100 * c["single-session_cut"]))

    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print("wrote", args.json)


if __name__ == "__main__":
    main()
