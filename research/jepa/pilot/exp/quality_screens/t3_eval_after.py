#!/usr/bin/env python3
"""T3 evaluation: keyword router, dense_route, semantic head (raw model and
route() with guards), and the real handle path with/without
REBAR_SEMANTIC_FALLBACK=1, on the keyword-free paraphrase set and negatives.

Read-only against repo artifacts; uses temp registry/data only. Writes
t3_eval.json next to this script.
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

WORK = tempfile.mkdtemp(prefix="t3_eval_")
os.makedirs(os.path.join(WORK, "users"), exist_ok=True)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import rebartools.tool_ctl as tc  # noqa: E402
shutil.copy(tc.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])
sys.path.insert(0, ROOT)
import organ.dense_route as dr  # noqa: E402
import organ.semantic_route as sr  # noqa: E402

ART = os.path.join(ROOT, "organ", "semantic_head.npz")

Q = json.load(open(os.path.join(HERE, "..", "matrix", "t3_queries.json")))
POS = Q["positives"]
NEG = Q["negatives"]
ALL = POS + NEG
TEXTS = [r["text"] for r in ALL]


def fresh_ctl(root):
    return tc.ToolCtl(user="u", data=root)


ctl0 = fresh_ctl(WORK)
TOOLS = ctl0.tools
TOOL_NAMES = set(TOOLS)


def summarize_pos(preds, rows=POS, tag="pred"):
    """preds: list aligned with rows of None or (tool, action) or dict."""
    per_tool = {}
    per_action = {}
    total = {"n": 0, "tool": 0, "action": 0, "routed": 0, "abstain": 0,
             "wrong_tool": 0, "right_tool_wrong_action": 0}
    fails = []
    for r, p in zip(rows, preds):
        if p is not None and isinstance(p, dict):
            p = (p.get("tool"), p.get("action"))
        k = r["tool"]
        a = per_tool.setdefault(k, {"n": 0, "tool": 0, "action": 0, "routed": 0})
        total["n"] += 1
        a["n"] += 1
        if p is None:
            total["abstain"] += 1
            continue
        total["routed"] += 1
        a["routed"] += 1
        aa = per_action.setdefault(r["action"], {"n": 0, "tool": 0, "action": 0, "routed": 0})
        aa["n"] += 1
        aa["routed"] += 1
        if p[0] == r["tool"]:
            total["tool"] += 1
            a["tool"] += 1
            aa["tool"] += 1
            if p[1] == r["action"]:
                total["action"] += 1
                a["action"] += 1
                aa["action"] += 1
            else:
                total["right_tool_wrong_action"] += 1
                if len(fails) < 30:
                    fails.append({"text": r["text"], "want": [r["tool"], r["action"]],
                                  "got": [p[0], p[1]], "kind": "right_tool_wrong_action",
                                  "keyword_outcome": r.get("keyword_outcome")})
        else:
            total["wrong_tool"] += 1
            if len(fails) < 30:
                fails.append({"text": r["text"], "want": [r["tool"], r["action"]],
                              "got": [p[0], p[1]], "kind": "wrong_tool",
                              "keyword_outcome": r.get("keyword_outcome")})
    for d in (per_tool, per_action):
        for k, v in d.items():
            v["tool_acc"] = round(v["tool"] / v["n"], 3)
            v["action_acc"] = round(v["action"] / v["n"], 3)
            v["routed_rate"] = round(v["routed"] / v["n"], 3)
    total["tool_top1"] = round(total["tool"] / total["n"], 3)
    total["action_top1"] = round(total["action"] / total["n"], 3)
    total["routed_rate"] = round(total["routed"] / total["n"], 3)
    total["cond_tool"] = round(total["tool"] / total["routed"], 3) if total["routed"] else None
    total["cond_action"] = round(total["action"] / total["routed"], 3) if total["routed"] else None
    return {"tag": tag, "total": total, "per_tool": per_tool,
            "per_action": per_action, "failures": fails}


def summarize_neg(preds, rows=NEG, tag="pred"):
    by = {}
    fails = []
    for r, p in zip(rows, preds):
        if p is not None and isinstance(p, dict):
            p = (p.get("tool"), p.get("action"))
        t = r.get("subtype", "other")
        d = by.setdefault(t, {"n": 0, "false_route": 0})
        d["n"] += 1
        if p is not None:
            d["false_route"] += 1
            if len(fails) < 30:
                fails.append({"text": r["text"], "subtype": t,
                              "got": [p[0], p[1]]})
    n = len(rows)
    fr = sum(1 for p in preds if p is not None)
    for d in by.values():
        d["false_route_rate"] = round(d["false_route"] / max(1, d["n"]), 3)
    return {"tag": tag, "n": n, "false_route": fr,
            "false_route_rate": round(fr / max(1, n), 3), "by_subtype": by,
            "examples": fails}


# ---------------------------------------------------------------- keyword
kw_tools = []
kw_ambiguous = 0
for r in ALL:
    hits = ctl0.route(r["text"])
    if isinstance(hits, dict):
        kw_ambiguous += 1
        kw_tools.append(None)
    else:
        kw_tools.append(hits)
pos_kw = [(kw_tools[i], None) if kw_tools[i] is not None else None for i in range(len(POS))]
neg_kw = [(kw_tools[len(POS) + i], None) if kw_tools[len(POS) + i] is not None else None for i in range(len(NEG))]
res = {
    "artifact": ART,
    "queries": {"n_positive": len(POS), "n_negative": len(NEG),
                "neg_subtypes": Q["neg_type_counts"]},
    "keyword_router": {
        "positive": summarize_pos(pos_kw, tag="keyword"),
        "negative": summarize_neg(neg_kw, tag="keyword"),
        "ambiguous": kw_ambiguous,
        "note": "keyword router returns tool only; action is not predicted",
    },
}

# ---------------------------------------------------------------- dense_route
idx = dr.build_index(TOOLS)
dense_preds = []
for r in ALL:
    top, margin = dr.route(r["text"].lower(), idx)
    dense_preds.append((top, None) if top is not None else None)


def dense_rank(text):
    q = dr.embed_text(text.lower())
    scores = sorted(((dr.cosine(q, emb), name) for name, emb in idx.items()),
                    reverse=True)
    return [n for _, n in scores[:3]]


d_rec3 = sum(1 for r in POS if r["tool"] in dense_rank(r["text"])) / max(1, len(POS))
dpos = dense_preds[:len(POS)]
dneg = dense_preds[len(POS):]
dp = summarize_pos(dpos, tag="dense")
dp["recall@3"] = round(d_rec3, 3)
res["dense_route"] = {
    "positive": dp,
    "negative": summarize_neg(dneg, tag="dense"),
}

# ---------------------------------------------------------------- semantic model
os.environ.setdefault("REBAR_SEMANTIC_HEAD", ART)
sr.reset_cache()
state = sr._ensure_locked()
if state is None:
    print("semantic head unavailable")
    sys.exit(1)
classes = [str(c) for c in state["classes"]]
import numpy as np  # noqa: E402
import torch  # noqa: E402


def feats(texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        norms = []
        for t in chunk:
            n = sr.normalize_text(t)
            norms.append(n)
        rows = []
        keep = []
        for b, n in enumerate(norms):
            if n is None:
                rows.append([sr.EOT] + list(b"\ntool> "))
                keep.append(False)
            else:
                rows.append([sr.EOT] + list(sr._encode(n)) + sr.TOOL_PREFIX)
                keep.append(True)
        lens = [len(r) for r in rows]
        width = max(lens)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        for b, row in enumerate(rows):
            ids[b, :len(row)] = torch.tensor(row, dtype=torch.long)
        state["captured"].clear()
        with torch.no_grad():
            state["model"](ids)
        hidden = state["captured"][-1]
        for b in range(len(rows)):
            h = hidden[b, :lens[b]].detach().to(torch.float32).cpu().numpy()
            out.append(sr._row_feature(state, h))
    return np.stack(out)


X = feats(TEXTS)
xx = (X - state["mu"]) / state["sd"]
scores = xx @ state["W"].T + state["b"]
# softmax
z = scores - scores.max(axis=1, keepdims=True)
probs = np.exp(z)
probs = probs / probs.sum(axis=1, keepdims=True)
raw_preds = []
tool_scores = np.full((len(TEXTS), len(TOOL_NAMES)), -1e9, dtype=np.float64)
tname_list = sorted(TOOL_NAMES)
tname_idx = {n: i for i, n in enumerate(tname_list)}
for ci, c in enumerate(classes):
    if c == "none:none":
        continue
    tn = c.split(":", 1)[0]
    if tn in tname_idx:
        tool_scores[:, tname_idx[tn]] = np.maximum(
            tool_scores[:, tname_idx[tn]], probs[:, ci])
for i in range(len(TEXTS)):
    lab = classes[int(np.argmax(scores[i]))]
    if lab == "none:none":
        raw_preds.append(None)
    else:
        t, a = lab.split(":", 1)
        raw_preds.append((t, a))
raw_pos = summarize_pos(raw_preds[:len(POS)], tag="raw_argmax")
raw_pos["recall@3"] = round(sum(
    1 for i, r in enumerate(POS)
    if r["tool"] in [tname_list[j] for j in np.argsort(-tool_scores[i])[:3]]
) / max(1, len(POS)), 3)
raw_neg = summarize_neg(raw_preds[len(POS):], tag="raw_argmax")
# semantic route() with guards/policy
t0 = time.time()
route_preds = []
for _st in range(0, len(TEXTS), 256):
    route_preds.extend(sr.route_many(TEXTS[_st:_st + 256], tools=TOOL_NAMES, batch_size=8))
route_ms = round(1000 * (time.time() - t0) / len(TEXTS), 2)
rpos = summarize_pos(route_preds[:len(POS)], tag="route")
rneg = summarize_neg(route_preds[len(POS):], tag="route")
res["semantic_head"] = {
    "raw_argmax": {"positive": raw_pos, "negative": raw_neg},
    "route": {"positive": rpos, "negative": rneg,
              "ms_per_query": route_ms},
}


# ---------------------------------------------------------------- handle paths
def run_handle(mode):
    flag = mode == "fallback"
    old_fb = os.environ.get("REBAR_SEMANTIC_FALLBACK")
    old_head = os.environ.get("REBAR_SEMANTIC_HEAD")
    os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)
    os.environ.pop("REBAR_SEMANTIC_HEAD", None)
    if flag:
        os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
        os.environ["REBAR_SEMANTIC_HEAD"] = ART
    root = os.path.join(WORK, "run_" + mode)
    os.makedirs(os.path.join(root, "users"), exist_ok=True)
    out = []
    t0 = time.time()
    for text in TEXTS:
        ctl = fresh_ctl(root)
        try:
            resp = ctl.handle(text)
        except Exception as exc:
            out.append({"status": "error", "reason": repr(exc),
                        "tool": None, "action": None})
            continue
        if not isinstance(resp, dict):
            out.append({"status": None, "reason": None, "tool": None,
                        "action": None})
            continue
        status = resp.get("status")
        routed = status not in (None, "abstain", "error")
        tool = resp.get("tool") if routed else None
        action = resp.get("action") if routed else None
        if tool not in TOOL_NAMES:
            tool = None
            action = None
        out.append({"status": status, "reason": resp.get("reason"),
                    "tool": tool, "action": action})
    ms = round(1000 * (time.time() - t0) / len(TEXTS), 2)
    if old_fb is None:
        os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)
    else:
        os.environ["REBAR_SEMANTIC_FALLBACK"] = old_fb
    if old_head is None:
        os.environ.pop("REBAR_SEMANTIC_HEAD", None)
    else:
        os.environ["REBAR_SEMANTIC_HEAD"] = old_head
    return {"rows": out, "ms_per_query": ms}


for mode in ("keyword", "fallback"):
    h = run_handle(mode)
    rows = h["rows"]
    pos_preds = [(r["tool"], r["action"]) if r["tool"] is not None else None
                 for r in rows[:len(POS)]]
    neg_preds = [(r["tool"], r["action"]) if r["tool"] is not None else None
                 for r in rows[len(POS):]]
    neg_by = {}
    for r, rn in zip(rows[len(POS):], NEG):
        st = rn["subtype"]
        d = neg_by.setdefault(st, {})
        key = (r["status"], r["reason"])
        d[str(key)] = d.get(str(key), 0) + 1
    res["handle_" + mode] = {
        "positive": summarize_pos(pos_preds, tag="handle_" + mode),
        "negative": summarize_neg(neg_preds, tag="handle_" + mode),
        "ms_per_query": h["ms_per_query"],
        "negative_status_reasons": neg_by,
    }

with open(os.path.join(HERE, "t3_eval_after.json"), "w") as fh:
    json.dump(res, fh, indent=1)

summary = {}
for name in ("keyword_router", "dense_route", "semantic_head", "handle_keyword", "handle_fallback"):
    d = res[name]
    if name == "keyword_router":
        pos = d["positive"]["total"]
        neg = d["negative"]
    elif name == "dense_route" or name == "handle_keyword" or name == "handle_fallback":
        pos = d["positive"]["total"]
        neg = d["negative"]
    else:
        pos = d["route"]["positive"]["total"]
        neg = d["route"]["negative"]
    summary[name] = {
        "tool_top1": pos["tool_top1"], "action_top1": pos["action_top1"],
        "routed_rate": pos["routed_rate"], "cond_tool": pos["cond_tool"],
        "cond_action": pos["cond_action"], "recall@3": d.get("recall@3") or (
            d["positive"].get("recall@3") if isinstance(d.get("positive"), dict) else None),
        "false_route": neg["false_route"], "false_route_rate": neg["false_route_rate"],
        "by_subtype": {k: v["false_route_rate"] for k, v in neg["by_subtype"].items()},
    }
print(json.dumps(summary, indent=1))
