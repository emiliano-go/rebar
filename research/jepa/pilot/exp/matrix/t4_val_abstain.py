#!/usr/bin/env python3
"""T4 follow-up: real handle on research/jepa/data/val.jsonl with the current
artifact + fallback; classify remaining positive abstentions."""
import json, os, shutil, sys, tempfile, collections
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
WORK = tempfile.mkdtemp(prefix="t4_val_")
os.makedirs(os.path.join(WORK, "users"), exist_ok=True)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
os.environ["REBAR_SEMANTIC_HEAD"] = os.path.join(ROOT, "organ", "semantic_head.npz")
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import rebartools.tool_ctl as tc
shutil.copy(tc.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])
sys.path.insert(0, ROOT)
rows = [json.loads(l) for l in open(os.path.join(ROOT, "research/jepa/data/val.jsonl")) if l.strip()]

def fresh(root):
    return tc.ToolCtl(user="u", data=root)

root = os.path.join(WORK, "run")
os.makedirs(os.path.join(root, "users"), exist_ok=True)
abstains = []
ok = 0
wrong = 0
for r in rows:
    if r["tool"] == "none":
        continue
    ctl = fresh(root)
    try:
        resp = ctl.handle(r["text"])
    except Exception as e:
        abstains.append({"text": r["text"], "tool": r["tool"], "action": r["action"], "reason": "error:"+repr(e)[:80]})
        continue
    status = resp.get("status") if isinstance(resp, dict) else None
    routed = status not in (None, "abstain", "error")
    if routed:
        got_t = resp.get("tool"); got_a = resp.get("action")
        if got_t == r["tool"] and got_a == r["action"]:
            ok += 1
        else:
            wrong += 1
            if len(abstains) < 300:
                abstains.append({"text": r["text"], "tool": r["tool"], "action": r["action"],
                                 "got_tool": got_t, "got_action": got_a,
                                 "status": status, "reason": resp.get("reason"),
                                 "kind": "wrong"})
    else:
        abstains.append({"text": r["text"], "tool": r["tool"], "action": r["action"],
                         "status": status, "reason": resp.get("reason") if isinstance(resp, dict) else None,
                         "detail": (resp.get("detail") if isinstance(resp, dict) else None),
                         "kind": "abstain"})
by_reason = collections.Counter((a.get("status"), a.get("reason"), a.get("kind")) for a in abstains if a.get("kind") == "abstain")
by_tool = collections.Counter((a["tool"], a.get("reason"), a.get("kind")) for a in abstains if a.get("kind") == "abstain")
out = {"positive_rows": sum(1 for r in rows if r["tool"] != "none"),
       "correct": ok, "wrong": wrong, "abstain": sum(1 for a in abstains if a.get("kind") == "abstain"),
       "by_reason": [[list(k), v] for k, v in by_reason.most_common()],
       "by_tool_reason": [[list(k), v] for k, v in by_tool.most_common(30)],
       "samples": abstains[:120]}
json.dump(out, open(os.path.join(HERE, "t4_val_abstain.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("positive_rows", "correct", "wrong", "abstain", "by_reason")}, indent=1))
