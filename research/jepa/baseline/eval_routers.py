"""Baseline router evaluation on research/jepa/data/val.jsonl.

Compares the deterministic keyword router (ToolCtl.route) with the
hashed-n-gram dense router (organ/dense_route.py) on the same held-out
rows. Read-only against repo sources; prints JSON.
"""
import json, os, sys, tempfile, time, statistics, resource
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
from rebartools import tool_ctl
from organ import dense_route as dr

VAL = os.path.join(ROOT, "research", "jepa", "data", "val.jsonl")
rows = [json.loads(l) for l in open(VAL) if l.strip()]
ctl = tool_ctl.ToolCtl(user="jepa_eval", data=tempfile.mkdtemp(prefix="jepa_eval_"))
tools = ctl.tools
idx = dr.build_index(tools)

def keyword_route(text):
    return ctl.route(text)

def dense_route(text):
    top, margin = dr.route(text.lower(), idx)
    return top, margin

def dense_rank(text, k=5):
    q = dr.embed_text(text.lower())
    scores = sorted(((dr.cosine(q, e), n) for n, e in idx.items()), reverse=True)
    return [n for _, n in scores[:k]]

# ---- keyword ----
t0 = time.perf_counter()
kw_out = [keyword_route(r["text"]) for r in rows]
kw_ms = (time.perf_counter() - t0) * 1000 / len(rows)

def kw_correct(out, gold):
    if isinstance(out, dict):
        return gold in out.get("ambiguous_tools", [])
    if gold == "none":
        return out is None or out == "none"
    return out == gold

kw_pos = [i for i, r in enumerate(rows) if r["tool"] != "none"]
kw_neg = [i for i, r in enumerate(rows) if r["tool"] == "none"]
kw_top1 = sum(kw_correct(kw_out[i], rows[i]["tool"]) for i in kw_pos)
kw_abstain = sum(1 for i in kw_pos if kw_out[i] is None or kw_out[i] == "none")
kw_ambig = sum(1 for i in kw_pos if isinstance(kw_out[i], dict))
kw_false_neg = sum(1 for i in kw_neg if not (kw_out[i] is None or kw_out[i] == "none"))

# ---- dense ----
t0 = time.perf_counter()
dn_out = [dense_route(r["text"]) for r in rows]
dn_ms = (time.perf_counter() - t0) * 1000 / len(rows)
t0 = time.perf_counter()
dn_ranks = [dense_rank(r["text"]) for r in rows]
dn_rank_ms = (time.perf_counter() - t0) * 1000 / len(rows)

dn_pos = kw_pos; dn_neg = kw_neg
dn_top1 = sum(1 for i in dn_pos if dn_out[i][0] == rows[i]["tool"])
dn_abstain = sum(1 for i in dn_pos if dn_out[i][0] is None)
dn_false_neg = sum(1 for i in dn_neg if dn_out[i][0] is not None)
rc = {}
for k in (1, 3, 5):
    rc[f"recall@{k}"] = sum(1 for i in dn_pos if rows[i]["tool"] in dn_ranks[i][:k])

rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
idx_bytes = sum(len(e) * 8 for e in idx.values() if isinstance(e, dict))
# more meaningful: python-level size of sparse dicts
idx_bytes = sum(sys.getsizeof(e) for e in idx.values())
out = {
    "rows": len(rows), "positives": len(kw_pos), "negatives": len(kw_neg),
    "tools": sorted(tools),
    "keyword": {
        "top1": kw_top1, "top1_acc": round(kw_top1 / len(kw_pos), 4),
        "abstain_on_positive": kw_abstain, "abstain_rate_pos": round(kw_abstain / len(kw_pos), 4),
        "ambiguous": kw_ambig,
        "false_route_on_negative": kw_false_neg, "false_route_rate": round(kw_false_neg / len(kw_neg), 4),
        "ms_per_query": round(kw_ms, 3),
    },
    "dense_route": {
        "top1": dn_top1, "top1_acc": round(dn_top1 / len(dn_pos), 4),
        "recall": rc,
        "abstain_on_positive": dn_abstain, "abstain_rate_pos": round(dn_abstain / len(dn_pos), 4),
        "false_route_on_negative": dn_false_neg, "false_route_rate": round(dn_false_neg / len(dn_neg), 4),
        "route_ms_per_query": round(dn_ms, 3),
        "rank_ms_per_query": round(dn_rank_ms, 3),
    },
    "process_maxrss_kb": rss_kb, "dense_index_python_bytes": idx_bytes,
}
print(json.dumps(out, indent=2))
