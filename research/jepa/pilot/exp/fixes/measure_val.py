#!/usr/bin/env python3
"""Before/after val policy measurement for the semantic fallback fixes.

keyword-only vs keyword+semantic fallback (with B4 no_action action recovery,
OOD guard, hot reload) through the real ToolCtl.handle on the 700-row split.
Isolated registry/data roots; read-only against the repo artifact.
"""
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
WORK = tempfile.mkdtemp(prefix="fixes_val_")
os.makedirs(os.path.join(WORK, "users"), exist_ok=True)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import rebartools.tool_ctl as tc  # noqa: E402

shutil.copy(tc.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])
ROWS = [json.loads(l) for l in open(os.path.join(ROOT, "research", "jepa", "data", "val.jsonl"))
        if l.strip()]
ART = os.path.join(ROOT, "organ", "semantic_head.npz")


def run(mode):
    os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)
    os.environ.pop("REBAR_SEMANTIC_HEAD", None)
    if mode == "fallback":
        os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
        os.environ["REBAR_SEMANTIC_HEAD"] = ART
    root = tempfile.mkdtemp(prefix="fixes_val_%s_" % mode)
    ctl = tc.ToolCtl(user="u", data=root)
    out = []
    t0 = time.time()
    for r in ROWS:
        resp = ctl.handle(r["text"])
        routed = resp.get("status") not in (None, "abstain", "error")
        out.append({
            "text": r["text"], "want": [r["tool"], r["action"]],
            "status": resp.get("status"), "reason": resp.get("reason"),
            "raw_tool": resp.get("tool"), "raw_action": resp.get("action"),
            "tool": resp.get("tool") if routed else None,
            "action": resp.get("action") if routed else None,
        })
    return {"rows": out, "ms": round(1000 * (time.time() - t0) / len(ROWS), 2)}


def metrics(res):
    pos = [r for r in res["rows"] if r["want"][0] != "none"]
    neg = [r for r in res["rows"] if r["want"][0] == "none"]
    tool = sum(1 for r in pos if r["tool"] == r["want"][0])
    act = sum(1 for r in pos if r["tool"] == r["want"][0] and r["action"] == r["want"][1])
    routed = sum(1 for r in pos if r["tool"] is not None)
    reasons = {}
    for r in pos:
        if r["status"] == "abstain":
            reasons[r["reason"] or "abstain"] = reasons.get(r["reason"] or "abstain", 0) + 1
    fr = [r for r in neg if r["tool"] is not None]
    return {"n_pos": len(pos), "n_neg": len(neg),
            "tool_acc": round(tool / len(pos), 3),
            "action_acc": round(act / len(pos), 3),
            "cond_action": round(act / max(1, routed), 3),
            "routed_rate": round(routed / len(pos), 3),
            "abstain_reasons": reasons,
            "false_route": len(fr),
            "false_route_rate": round(len(fr) / max(1, len(neg)), 3),
            "ms_per_query": res["ms"]}


kw = run("keyword_only")
fb = run("fallback")
kx = {r["text"]: r for r in kw["rows"]}
fx = {r["text"]: r for r in fb["rows"]}
notool = [t for t, r in kx.items() if r["want"][0] != "none" and r["tool"] is None]
noact = [t for t, r in kx.items() if r["want"][0] != "none"
         and r["reason"] == "no_action"]
fixed_notool = [t for t in notool if fx[t]["tool"] == kx[t]["want"][0]
                and fx[t]["action"] == kx[t]["want"][1]]
recovered_notool = [t for t in notool if fx[t]["tool"] == kx[t]["want"][0]]
changed = [t for t, r in kx.items() if r["tool"] is not None
           and (fx[t]["tool"], fx[t]["action"]) != (r["tool"], r["action"])]
lost = [t for t, r in kx.items() if r["want"][0] != "none" and r["tool"] == r["want"][0]
        and fx[t]["tool"] != r["want"][0]]
# no_action rows: keyword tool kept, action recovered
noact_tool_kept = [t for t in noact if fx[t]["raw_tool"] == kx[t]["raw_tool"]]
noact_action_fixed = [t for t in noact if fx[t]["raw_tool"] == kx[t]["raw_tool"]
                      and fx[t]["raw_action"] == kx[t]["want"][1]
                      and fx[t]["reason"] != "no_action"]
noact_changed_tool = [t for t in noact if fx[t]["raw_tool"] != kx[t]["raw_tool"]]
out = {"keyword_only": metrics(kw), "fallback": metrics(fb),
       "keyword_no_tool_positives": len(notool),
       "fallback_recovered_same_tool_from_no_tool": len(recovered_notool),
       "fallback_fixed_tool_and_action_from_no_tool": len(fixed_notool),
       "keyword_no_action_positives": len(noact),
       "no_action_tool_kept": len(noact_tool_kept),
       "no_action_action_fixed": len(noact_action_fixed),
       "no_action_changed_tool": len(noact_changed_tool),
       "fallback_changed_when_keyword_had_tool": len(changed),
       "fallback_lost_correct_keyword_tool": len(lost),
       "examples": {
           "no_action_fixed": [{"text": t, "want": kx[t]["want"],
                                "raw_tool": fx[t]["raw_tool"],
                                "raw_action": fx[t]["raw_action"],
                                "status": fx[t]["status"],
                                "reason": fx[t]["reason"]}
                               for t in noact_action_fixed[:15]],
           "changed": [{"text": t, "keyword": [kx[t]["tool"], kx[t]["action"]],
                        "fallback": [fx[t]["tool"], fx[t]["action"]],
                        "want": kx[t]["want"]} for t in changed[:10]],
       }}
json.dump({"metrics": out, "keyword_rows": kw["rows"], "fallback_rows": fb["rows"]},
          open(os.path.join(HERE, "val_metrics.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
print(json.dumps(out["examples"]["no_action_fixed"][:8], indent=1)[:1200])
