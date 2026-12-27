#!/usr/bin/env python3
"""Isolation checks for the multi-turn harness.

Modes:
  --shuffle : run all 800 episodes in one process in a shuffled order.
  --per-process : run every episode in its own forked child process.

Both modes use the same default-head configuration as the official runner
(apply_defaults) and the same agent/checker path.  Results are compared row
by row with --target when supplied.
"""
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "tool_system")); sys.path.insert(0, ROOT)

from organ.head_registry import apply_defaults
apply_defaults()

from mt_oracle_ablations import CATEGORIES, DATA
import bfcl_support
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_runner import MODEL_NAME, _multi_turn_with_agent, user_text


def load_all():
    rows = []
    for cat in CATEGORIES:
        epath = os.path.join(DATA, "BFCL_v4_%s.json" % cat)
        entries = [json.loads(line) for line in open(epath)]
        ppath = os.path.join(DATA, "possible_answer", "BFCL_v4_%s.json" % cat)
        possible = {}
        for line in open(ppath):
            row = json.loads(line); possible[row["id"]] = row["ground_truth"]
        for i, entry in enumerate(entries):
            rows.append((cat, i, entry, possible.get(entry["id"], [])))
    return rows


def run_one(cat, entry, possible):
    # Ensure the child starts from the official defaults too (env already set).
    apply_defaults()
    try:
        from bfcl_isolation import reset_mock_defaults
        reset_mock_defaults()
    except Exception:
        pass
    decoded, marks = _multi_turn_with_agent(cat, entry, DATA)
    try:
        chk = multi_turn_checker(decoded, possible, entry, cat, MODEL_NAME)
        valid = bool(chk.get("valid"))
        err = "" if valid else (chk.get("error_type") or "invalid")
    except Exception as exc:
        valid = False; err = "adapter_error:%s" % type(exc).__name__
        decoded = []
    return {"id": entry["id"], "category": cat, "valid": valid,
            "error_type": err, "calls": decoded}


def _worker(conn, cat, entry, possible):
    try:
        conn.send(run_one(cat, entry, possible))
    except Exception as exc:
        conn.send({"id": entry.get("id"), "category": cat, "valid": False,
                   "error_type": "worker_error:%s" % type(exc).__name__,
                   "calls": []})
    finally:
        conn.close()


def run_per_process(rows):
    import multiprocessing as mp
    # Load the optional planner once before forking so each child inherits it
    # instead of reloading weights 800 times.
    if os.environ.get("REBAR_MT_PLANNER", "").strip() not in ("", "0"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            from organ.mt_plan import get_mt_planner
            planner = get_mt_planner()._get()
            ensure = getattr(planner, "_ensure", None)
            if callable(ensure):
                ensure()
        except Exception as exc:
            print("PLANNER_PRELOAD_FAILED", type(exc).__name__, str(exc)[:200], flush=True)
    ctx = mp.get_context("fork")
    out = []
    for idx, (cat, i, entry, possible) in enumerate(rows):
        parent, child = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_worker, args=(child, cat, entry, possible))
        p.start(); child.close()
        try:
            res = parent.recv()
        except EOFError:
            res = {"id": entry["id"], "category": cat, "valid": False,
                   "error_type": "worker_eof", "calls": []}
        finally:
            parent.close()
        p.join()
        out.append(res)
        if (idx + 1) % 50 == 0:
            print("PER_PROCESS %d/%d" % (idx + 1, len(rows)), flush=True)
    return out


def run_shuffled(rows, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    out = []
    import sys as _sys
    for idx, (cat, i, entry, possible) in enumerate(rows):
        out.append(run_one(cat, entry, possible))
        if (idx + 1) % 100 == 0:
            print("SHUFFLED %d/%d" % (idx + 1, len(rows)), flush=True)
    return out


def compare(results, target):
    if not target or not os.path.isfile(target):
        return None
    data = json.load(open(target))
    trows = {}
    for cat, rows in data.get("rows", {}).items():
        for r in rows:
            trows[r["id"]] = r
    mism = []
    for r in results:
        t = trows.get(r["id"])
        if t is None:
            mism.append({"id": r["id"], "why": "missing_target"})
            continue
        if bool(r["valid"]) != bool(t["valid"]):
            mism.append({"id": r["id"], "why": "valid",
                         "got": r["valid"], "want": t["valid"],
                         "got_err": r["error_type"], "want_err": t.get("error_type")})
        elif r["calls"] != t.get("calls"):
            mism.append({"id": r["id"], "why": "calls"})
    return {"target": target, "compared": len(results),
            "mismatches": mism, "identical": not mism}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--per-process", action="store_true")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--target", default="/data/agent-work/tmp/bfcl_v4_mt_baseline_argmerge3_1.json")
    ap.add_argument("--out", default="/data/agent-work/tmp/mt_isolation.json")
    args = ap.parse_args()
    if not args.shuffle and not args.per_process:
        ap.error("choose --shuffle or --per-process")
    t0 = time.time()
    rows = load_all()
    print("LOADED", len(rows), "PLANNER", os.environ.get("REBAR_MT_PLANNER"), flush=True)
    results = run_shuffled(rows, args.seed) if args.shuffle else run_per_process(rows)
    comp = compare(results, args.target)
    out = {"mode": "shuffle" if args.shuffle else "per_process",
           "elapsed_s": round(time.time() - t0, 2),
           "n": len(results), "valid": sum(1 for r in results if r["valid"]),
           "results": results, "compare": comp}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("WROTE", args.out, "valid", out["valid"], "elapsed", out["elapsed_s"])
    if comp:
        print("IDENTICAL", comp["identical"], "MISMATCHES", len(comp["mismatches"]))
        for m in comp["mismatches"][:20]:
            print("MISMATCH", m)


if __name__ == "__main__":
    main()
