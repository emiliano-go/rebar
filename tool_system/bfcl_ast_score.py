#!/usr/bin/env python3
"""BFCL AST accuracy, scored by the official Berkeley checker.

bfcl_run.py measures Rebar's own ladder (route / action / args rungs).  This
file is the comparable number: every turn's tool call is converted to the
Berkeley Function Calling Leaderboard's ``model_output`` shape and fed to
the official ``ast_checker`` from the BFCL repository, so the score is
"valid" or not by the leaderboard's own rules (function name, required
arguments, types, and the accepted value alternatives in possible_answer).

What is adapted, exactly:
* Data: the official BFCL v4 files (``BFCL_v4_simple_python.json`` and
  ``possible_answer/BFCL_v4_simple_python.json``) - same instances, same
  gold answers.
* System: Rebar's user-facing turn surface (``ToolCtl.handle``) with the
  instance's own function list registered, one fresh data root per
  instance.
* The official checker is imported from the BFCL package, with one stub:
  its model-name registry is replaced by a single ``rebar`` entry
  (``underscore_to_dot=False``) because the registry otherwise imports
  every vendor SDK.  The AST logic itself is untouched.
* Only the simple (single-call) category is scored: Rebar has no parallel
  or multi-turn hidden state, so scoring those would measure the adapter,
  not the system.

Run (the official package lives in /data/gorilla and needs the BFCL venv):
  PYTHONPATH=/data/gorilla/berkeley-function-call-leaderboard \\
  /data/agent-work/bfcl-venv/bin/python tool_system/bfcl_ast_score.py --limit 20
"""
import argparse
import json
import os
import sys
import tempfile
import time
import types
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")

import bfcl_run as B  # noqa: E402
import rebartools.tool_ctl as tc  # noqa: E402

DATA = os.environ.get(
    "BFCL_V4_DIR",
    "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")


def official_checker():
    """The BFCL ast_checker, with only its model registry stubbed."""
    stub = types.ModuleType("bfcl_eval.constants.model_config")
    stub.MODEL_CONFIG_MAPPING = {"rebar": SimpleNamespace(underscore_to_dot=False)}
    sys.modules.setdefault("bfcl_eval.constants.model_config", stub)
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    return ast_checker, Language.PYTHON


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def model_output(inst, r, specs):
    """The BFCL ``model_output`` for one Rebar turn."""
    bfcl_name = inst["function"][0]["name"]
    spec, arg_map, dropped = specs[bfcl_name]
    if r.get("status") != "done" or r.get("tool") != spec["name"]:
        return [], {"called": False, "dropped": dropped}
    record = r.get("record") or {}
    args = {arg: record[field] for arg, field in arg_map.items()
            if field in record}
    return [{bfcl_name: args}], {"called": True, "dropped": dropped}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simple",
                    default=os.path.join(DATA, "BFCL_v4_simple_python.json"))
    ap.add_argument("--possible",
                    default=os.path.join(DATA, "possible_answer",
                                         "BFCL_v4_simple_python.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ast_checker, language = official_checker()
    simple = load_jsonl(args.simple)
    possible = {d["id"]: d["ground_truth"]
                for d in load_jsonl(args.possible)}
    if args.offset or args.limit:
        simple = simple[args.offset:args.offset + args.limit or None]
    rows = []
    t0 = time.time()
    try:
        for idx, inst in enumerate(simple):
            specs = B._instance_specs(inst["function"])
            bfcl_name = inst["function"][0]["name"]
            if bfcl_name not in specs:
                rows.append({"id": inst["id"], "valid": False,
                             "note": "unsupported schema", "pred": None})
                continue
            ctl = tc.ToolCtl(
                user="bfcl-ast", data=tempfile.mkdtemp(prefix="bfcl_ast_"),
                registry={"tools": [v[0] for v in specs.values()]})
            q = inst["question"][0][0]["content"]
            try:
                r = ctl.handle(q)
            except Exception as exc:
                r = {"status": "error", "error": "%s: %s" % (type(exc).__name__, exc)}
            mo, meta = model_output(inst, r, specs)
            gold = possible.get(inst["id"])
            if gold is None:
                rows.append({"id": inst["id"], "valid": False,
                             "note": "no gold answer", "pred": mo})
                continue
            try:
                res = ast_checker(inst["function"], mo, gold, language,
                                  "simple", "rebar")
            except Exception as exc:
                res = {"valid": False,
                       "error": ["checker raised %s: %s"
                                 % (type(exc).__name__, exc)]}
            rows.append({"id": inst["id"], "valid": bool(res.get("valid")),
                         "error": res.get("error"),
                         "pred": mo, "called": meta["called"],
                         "dropped": meta["dropped"],
                         "status": r.get("status"), "reason": r.get("reason"),
                         "tool": r.get("tool")})
            if (idx + 1) % 25 == 0:
                done = sum(1 for x in rows if x["valid"])
                print("  %d/%d  valid=%d (%.1f%%)"
                      % (idx + 1, len(simple), done, 100.0 * done / (idx + 1)),
                      flush=True)
    finally:
        try:
            from rebartools import mcp_client
            mcp_client.client().close()
        except Exception:
            pass
    n = len(rows) or 1
    valid = sum(1 for r in rows if r["valid"])
    called = sum(1 for r in rows if r.get("called"))
    summary = {"benchmark": "BFCL-v4-simple-python", "n": len(rows),
               "valid": valid, "ast_accuracy": valid / n,
               "called": called, "called_rate": called / n,
               "unsupported_schema": sum(1 for r in rows
                                         if r.get("note") == "unsupported schema"),
               "elapsed_s": round(time.time() - t0, 1)}
    print("BFCL-v4 simple_python AST accuracy: %d/%d = %.4f  "
          "(called %d, unsupported %d, %.1fs)"
          % (valid, len(rows), summary["ast_accuracy"], called,
             summary["unsupported_schema"], summary["elapsed_s"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=1)
        print("wrote", args.out)
    print("BFCL-AST-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
