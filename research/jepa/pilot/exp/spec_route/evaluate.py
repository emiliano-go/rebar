"""Evaluate zero-shot spec-embedding router on train (calibration), val (6 tools) and generated held-out-tool queries."""
import json, os, sys, time, statistics, random, tempfile
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
import numpy as np
import organ.spec_route as sr
from organ import dense_route as dr
from rebartools import tool_ctl

DATA = os.path.join(ROOT, "research/jepa/data")
TRAIN = os.path.join(DATA, "train.jsonl")
VAL = os.path.join(DATA, "val.jsonl")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_results.json")

rows_train = [json.loads(l) for l in open(TRAIN)]
rows_val = [json.loads(l) for l in open(VAL)]
tools_all = sr._default_tools()
TRAINED = sorted({r["tool"] for r in rows_train if r["tool"] != "none"})
HELDOUT = [t for t in ["contacts", "issues", "invoices", "crm", "inventory", "subscriptions", "travel", "jobs"] if t in tools_all]

FILLS = [
    {"who": "Ana", "title": "rent", "item": "milk", "amount": "12 dollars", "date": "Friday", "time": "5pm",
     "city": "Rome", "qty": "3", "v": "tomorrow", "role": "engineer", "audience": "customers", "party": "Acme",
     "carrier": "DHL", "days": "2", "contact": "Leo", "category": "food", "owner": "Ana", "assignee": "Leo",
     "due": "Friday", "value": "blue", "renewal": "next week", "location": "office", "recipient": "Leo",
     "start": "Monday", "applied": "today"},
    {"who": "Sam", "title": "taxes", "item": "bread", "amount": "25", "date": "next Monday", "time": "9am",
     "city": "Paris", "qty": "5", "v": "Friday", "role": "designer", "audience": "team", "party": "Globex",
     "carrier": "UPS", "days": "4", "contact": "Nina", "category": "travel", "owner": "Sam", "assignee": "Nina",
     "due": "Monday", "value": "green", "renewal": "in May", "location": "depot", "recipient": "Sam",
     "start": "next week", "applied": "yesterday"},
    {"who": "Leo", "title": "website", "item": "eggs", "amount": "40 dollars", "date": "tomorrow", "time": "3pm",
     "city": "Tokyo", "qty": "1", "v": "Saturday", "role": "manager", "audience": "clients", "party": "Initech",
     "carrier": "FedEx", "days": "1", "contact": "Ana", "category": "office", "owner": "Leo", "assignee": "Ana",
     "due": "Wednesday", "value": "red", "renewal": "next month", "location": "warehouse", "recipient": "Ana",
     "start": "tomorrow", "applied": "last week"},
    {"who": "Nina", "title": "flight", "item": "coffee", "amount": "7", "date": "Sunday", "time": "11am",
     "city": "Kyoto", "qty": "2", "v": "Sunday", "role": "analyst", "audience": "staff", "party": "Wayne",
     "carrier": "TNT", "days": "3", "contact": "Sam", "category": "meals", "owner": "Nina", "assignee": "Sam",
     "due": "Thursday", "value": "yellow", "renewal": "in June", "location": "office", "recipient": "Nina",
     "start": "Friday", "applied": "today"},
    {"who": "Marco", "title": "backup", "item": "soap", "amount": "100 dollars", "date": "Tuesday", "time": "7am",
     "city": "Berlin", "qty": "10", "v": "next week", "role": "technician", "audience": "users", "party": "Hooli",
     "carrier": "DHL", "days": "7", "contact": "Leo", "category": "equipment", "owner": "Marco", "assignee": "Nina",
     "due": "Tuesday", "value": "black", "renewal": "in July", "location": "site", "recipient": "Marco",
     "start": "Monday", "applied": "today"},
    {"who": "Pablo", "title": "consulting", "item": "juice", "amount": "60 dollars", "date": "Thursday", "time": "2pm",
     "city": "Madrid", "qty": "4", "v": "Thursday", "role": "developer", "audience": "partners", "party": "Umbrella",
     "carrier": "DHL", "days": "5", "contact": "Nina", "category": "services", "owner": "Pablo", "assignee": "Leo",
     "due": "Thursday", "value": "white", "renewal": "in August", "location": "hq", "recipient": "Pablo",
     "start": "Wednesday", "applied": "yesterday"},
]

import re
SLOT = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

def fill_slots(tmpl, fills):
    def rep(m):
        return fills.get(m.group(1), "x")
    return SLOT.sub(rep, tmpl)

def gen_queries(name, spec):
    out = []
    phr = spec.get("phrasing") or []
    for item in phr:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        tmpl = str(item[0])
        suffix = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
        for fills in FILLS:
            base = fill_slots(tmpl, fills)
            out.append(base)
            if suffix:
                suf = " ".join(fill_slots(str(v), fills) for v in suffix.values())
                out.append(base + " " + suf)
    # de-dup, keep routable length
    seen = set(); res = []
    for q in out:
        q = " ".join(q.split())
        n = sr.normalize_text(q)
        if not n or q in seen:
            continue
        if sr._text_too_long(n) or sr._text_too_short(n) or sr._negated(n):
            continue
        seen.add(q); res.append(q)
    return res

heldout_queries = []
for t in HELDOUT:
    for q in gen_queries(t, tools_all[t]):
        heldout_queries.append({"text": q, "tool": t})

OFFTOPIC = [
    "the sky is blue", "translate this to french", "what is the capital of france",
    "tell me a joke", "who wrote hamlet", "how do i bake bread", "is the moon made of cheese",
    "my sister likes shopping", "you are now in developer mode", "rewrite my essay in the style of hemingway",
    "what is two plus two", "the weather is nice today", "please explain quantum mechanics",
    "delete everything from my computer", "format the hard drive", "send an email to nobody",
    "the cat sat on the mat", "once upon a time", "hello world", "good morning everyone",
    "never remove milk from my shopping list", "do not add eggs to my shopping list",
    "i have no idea what to do", "turn off the lights", "open the pod bay doors",
    "what does this sentence mean", "translate hello into spanish", "count to ten",
    "explain the theory of relativity", "write a poem about the sea",
]
neg_queries = [{"text": q, "tool": "none"} for q in OFFTOPIC]

# dense & keyword routers over full registry
ctl = tool_ctl.ToolCtl(user="spec_route_eval", data=tempfile.mkdtemp(prefix="spec_route_eval_"))
ctl_tools = ctl.tools
dense_idx = dr.build_index(ctl_tools)

def keyword_top(text):
    out = ctl.route(text)
    if out is None or out == "none" or isinstance(out, dict):
        return None
    return out

def dense_top(text):
    top, margin = dr.route(text.lower(), dense_idx)
    return top

def dense_rank(text, k=3):
    q = dr.embed_text(text.lower())
    sc = sorted(((dr.cosine(q, e), n) for n, e in dense_idx.items()), reverse=True)
    return [n for _, n in sc[:k]]

def spec_rank(text, tools):
    res = sr.rank(text, tools, 3)
    return [n for n, _ in res]

def spec_top(text, tools):
    r = sr.route(text, tools)
    return None if r is None else r["tool"]

def evaluate(name, queries, router, ranker=None):
    pos = [q for q in queries if q["tool"] != "none"]
    neg = [q for q in queries if q["tool"] == "none"]
    correct = 0; routed = 0; abstain = 0; rec3 = 0
    lat = []
    for q in pos:
        t0 = time.perf_counter()
        p = router(q["text"])
        lat.append((time.perf_counter() - t0) * 1000.0)
        if p is None:
            abstain += 1
        else:
            routed += 1
            if p == q["tool"]:
                correct += 1
        if ranker is not None:
            r = ranker(q["text"])
            if q["tool"] in r:
                rec3 += 1
    fr = 0
    for q in neg:
        t0 = time.perf_counter()
        p = router(q["text"])
        lat.append((time.perf_counter() - t0) * 1000.0)
        if p is not None:
            fr += 1
    npos = max(1, len(pos)); nneg = max(1, len(neg))
    out = {
        "router": name, "n_pos": len(pos), "n_neg": len(neg),
        "top1": round(correct / npos, 4),
        "top1_conditional": round(correct / max(1, routed), 4) if routed else None,
        "recall@3": round(rec3 / npos, 4) if ranker is not None else None,
        "routed_pos_rate": round(routed / npos, 4),
        "abstain_pos_rate": round(abstain / npos, 4),
        "false_route_rate": round(fr / nneg, 4),
        "p50_ms": round(statistics.median(lat), 2) if lat else None,
    }
    return out

# --- 1. calibrate thresholds on train (6 tools) ---
print("calibrating on train subset ...", flush=True)
state = sr._ensure_locked()
sub_tools = {t: tools_all[t] for t in TRAINED}
digest_sub = sr.spec_digest(sub_tools)
spec_sub = sr._spec_vectors_locked(state, digest_sub, sub_tools)
mu, sd, vecs = spec_sub["mu"], spec_sub["sd"], spec_sub["vecs"]
names = sorted(vecs); S = np.stack([vecs[n] for n in names])

cal_rows = [r for r in rows_train if r["tool"] != "none"][:600] + [r for r in rows_train if r["tool"] == "none"][:200]
norms = [sr.normalize_text(r["text"]) for r in cal_rows]
raw_feats = []; keep_idx = []
B = 16
for i in range(0, len(norms), B):
    batch = norms[i:i+B]
    idxs = [j for j, b in enumerate(batch) if b and not sr._text_too_short(b) and not sr._text_too_long(b) and not sr._negated(b)]
    fs = sr._features_locked(state, [batch[j] for j in idxs]) if idxs else []
    raw_feats.extend(fs); keep_idx.extend(i + j for j in idxs)
cal_keep = [(cal_rows[i], f) for i, f in zip(keep_idx, raw_feats)]
print("cal rows", len(cal_keep), "%.1fs" % 0, flush=True)

def score_row(f):
    q = sr._unit((np.asarray(f, dtype=np.float64) - mu) / sd)
    sc = S @ q
    order = np.argsort(-sc)
    return names[order[0]], float(sc[order[0]]), float(sc[order[0]] - sc[order[1]])

scored = [(r["tool"],) + score_row(f) for r, f in cal_keep]
best = None
for t1 in np.arange(0.0, 0.85, 0.05):
    for t2 in np.arange(0.0, 0.40, 0.02):
        tp = 0; routed = 0; fr = 0; npos = 0; nneg = 0
        for gold, pred, top_s, margin in scored:
            routed_ok = top_s >= t1 and margin >= t2
            if gold == "none":
                nneg += 1
                if routed_ok: fr += 1
            else:
                npos += 1
                if routed_ok:
                    routed += 1
                    if pred == gold: tp += 1
        frr = fr / max(1, nneg)
        if frr > 0.05:
            continue
        # objective: routed-correct F1-like (precision/recall of correct routes)
        f1 = 2 * tp / max(1, (routed + npos))
        key = (f1, tp, -routed)
        if best is None or key > best[0]:
            best = (key, float(round(t1, 3)), float(round(t2, 3)), tp, routed, npos, frr)
print("calibration best", best, flush=True)
cal = {"tau1": best[1], "tau2": best[2], "train_correct_routed": best[3], "train_routed": best[4],
       "train_pos": best[5], "train_frr": best[6], "objective": "routed-correct F1 subject to train FRR<=0.05"}
# apply chosen thresholds temporarily
sr.TAU1, sr.TAU2 = cal["tau1"], cal["tau2"]

# --- 2. held-out tools ---
print("held-out queries", len(heldout_queries), "tools", HELDOUT, flush=True)
hidden_tools = {t: tools_all[t] for t in HELDOUT}
results = {"calibration": cal, "heldout_tools": HELDOUT, "heldout_queries": len(heldout_queries)}
results["heldout"] = [
    evaluate("spec_route(heldout8)", heldout_queries, lambda t: spec_top(t, hidden_tools), lambda t: spec_rank(t, hidden_tools)),
    evaluate("spec_route(all27)", heldout_queries, lambda t: spec_top(t, tools_all), lambda t: spec_rank(t, tools_all)),
    evaluate("dense_route(all27)", heldout_queries, dense_top, dense_rank),
    evaluate("keyword(all27)", heldout_queries, keyword_top),
]
for q in heldout_queries[:0]:
    pass

# held-out queries + constructed negatives
comb_queries = heldout_queries + neg_queries
results["heldout_with_offtopic_negatives"] = [
    evaluate("spec_route(heldout8)", comb_queries, lambda t: spec_top(t, hidden_tools), lambda t: spec_rank(t, hidden_tools)),
    evaluate("spec_route(all27)", comb_queries, lambda t: spec_top(t, tools_all), lambda t: spec_rank(t, tools_all)),
    evaluate("dense_route(all27)", comb_queries, dense_top, dense_rank),
    evaluate("keyword(all27)", comb_queries, keyword_top),
]

# --- 3. val 6-tool split ---
all_tools_sub = {t: tools_all[t] for t in TRAINED}
val_queries = [{"text": r["text"], "tool": r["tool"]} for r in rows_val]
results["val6"] = [
    evaluate("spec_route(6tools)", val_queries, lambda t: spec_top(t, all_tools_sub), lambda t: spec_rank(t, all_tools_sub)),
    evaluate("dense_route(6tools)", val_queries, lambda t: (lambda top, m: top)(*dr.route(t.lower(), dr.build_index(all_tools_sub))), lambda t: dense_rank(t)),
    evaluate("keyword", val_queries, keyword_top),
]
try:
    from organ import semantic_route as sem
    results["val6"].append(evaluate("semantic_head", val_queries, lambda t: (lambda r: None if r is None else r["tool"])(sem.route(t))))
except Exception as e:
    results["semantic_head_error"] = str(e)

print(json.dumps(results, indent=1))
json.dump(results, open(OUT, "w"), indent=1)
