#!/usr/bin/env python3
"""T1: real-path policy comparison, keyword-only vs keyword+semantic fallback,
on the generated 27-tool query matrix. Isolated registry + temp data roots.

Read-only against the repo: copies the bundled registry to a temp file and
never touches organ/semantic_head.npz.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)

# isolate the engine BEFORE importing it
WORK = tempfile.mkdtemp(prefix="t1_policy_")
os.makedirs(os.path.join(WORK, "users"), exist_ok=True)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import rebartools.tool_ctl as tc  # noqa: E402

shutil.copy(tc.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])
Q = os.path.join(HERE, "t1_queries.json")
ROWS = json.load(open(Q))
ART = os.environ.get("T1_ART") or os.path.join(HERE, "t1_artifacts", "forced_27_tau030.npz")


def run(mode):
    os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)
    os.environ.pop("REBAR_SEMANTIC_HEAD", None)
    if mode == "fallback":
        os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
        os.environ["REBAR_SEMANTIC_HEAD"] = ART
    root = tempfile.mkdtemp(prefix="t1_%s_" % mode)
    ctl = tc.ToolCtl(user="u", data=root)
    out = []
    t0 = time.time()
    for r in ROWS:
        try:
            resp = ctl.handle(r["text"])
        except Exception as e:  # noqa: BLE001
            resp = {"status": "error", "exception": "%s: %s" % (type(e).__name__, e)}
        routed = resp.get("status") not in (None, "abstain", "error")
        out.append({
            "text": r["text"], "want": [r["tool"], r["action"]],
            "status": resp.get("status"), "reason": resp.get("reason"),
            "tool": resp.get("tool") if routed else None,
            "action": resp.get("action") if routed else None,
            "exception": resp.get("exception"),
        })
    dt = time.time() - t0
    return {"mode": mode, "rows": out, "wall_s": round(dt, 2),
            "ms_per_query": round(1000 * dt / max(1, len(ROWS)), 2)}


def metrics(res):
    pos = [r for r in res["rows"] if r["want"][0] != "none"]
    neg = [r for r in res["rows"] if r["want"][0] == "none"]
    tool = sum(1 for r in pos if r["tool"] == r["want"][0])
    act = sum(1 for r in pos if r["tool"] == r["want"][0] and r["action"] == r["want"][1])
    tool_routed = sum(1 for r in pos if r["tool"] is not None)
    reasons = {}
    for r in pos:
        if r["status"] == "abstain":
            reasons[r["reason"] or "abstain"] = reasons.get(r["reason"] or "abstain", 0) + 1
    fr = [r for r in neg if r["tool"] is not None]
    errors = [r for r in res["rows"] if r["exception"]]
    return {
        "n_pos": len(pos), "n_neg": len(neg),
        "tool_acc": round(tool / len(pos), 3),
        "action_acc": round(act / len(pos), 3),
        "cond_action": round(act / max(1, tool_routed), 3),
        "tool_routed_rate": round(tool_routed / len(pos), 3),
        "abstain_rate": round((len(pos) - tool_routed) / len(pos), 3),
        "abstain_reasons": reasons,
        "false_route": len(fr), "false_route_rate": round(len(fr) / max(1, len(neg)), 3),
        "exceptions": len(errors),
        "ms_per_query": res["ms_per_query"],
    }


def main():
    kw = run("keyword_only")
    fb = run("fallback")
    mk, mf = metrics(kw), metrics(fb)
    kx = {r["text"]: r for r in kw["rows"]}
    fx = {r["text"]: r for r in fb["rows"]}
    abst = [t for t, r in kx.items() if r["want"][0] != "none" and r["tool"] is None]
    fixed = [t for t in abst if fx[t]["tool"] == kx[t]["want"][0]
             and fx[t]["action"] == kx[t]["want"][1]]
    recovered = [t for t in abst if fx[t]["tool"] == kx[t]["want"][0]]
    broken = [t for t in kx if kx[t]["tool"] is not None
              and (fx[t]["tool"] != kx[t]["tool"]
                   or fx[t]["action"] != kx[t]["action"])]
    worse = [t for t in kx if kx[t]["want"][0] != "none" and kx[t]["tool"] == kx[t]["want"][0]
             and fx[t]["tool"] != kx[t]["want"][0]]
    out = {
        "keyword_only": mk, "fallback": mf,
        "keyword_abstained_on_positives": len(abst),
        "fallback_routed_same_tool": len(recovered),
        "fallback_fixed_tool_and_action": len(fixed),
        "keyword_routed_but_fallback_changed": len(broken),
        "fallback_lost_correct_tool": len(worse),
        "examples": {
            "abstain_fixed": [{"text": t, "got": [fx[t]["tool"], fx[t]["action"]]}
                              for t in recovered[:10]],
            "fallback_error": [{"text": t, "keyword": [kx[t]["tool"], kx[t]["action"]],
                                "fallback": [fx[t]["tool"], fx[t]["action"]]}
                               for t in broken[:10]],
        },
    }
    json.dump({"metrics": out, "keyword_rows": kw["rows"], "fallback_rows": fb["rows"]},
              open(os.path.join(HERE, os.environ.get("T1_OUT", "t1_policy.json")), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    print(json.dumps(out["examples"], indent=1)[:1200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
