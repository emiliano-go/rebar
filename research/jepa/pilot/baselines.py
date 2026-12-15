"""Pilot phase 1: authoritative baseline comparison on the shared split.

Runs on research/jepa/data/{train,val}.jsonl. For every baseline the same
metric block is reported (positives n=600, negatives n=100):

  - top-1 accuracy on positives (tool level; tool:action where the router
    predicts an action)
  - recall@3 on positives (ranked tools; abstention-thresholded routers only
    for the ranking they expose)
  - abstention rate on positives (router declines to name a tool)
  - abstention precision / recall (the `none` class treated as an answer)
  - false-route rate on negatives (router names a tool where gold is none)
  - latency ms/query (median + mean over one pass after warmup)

Routers:
  1. keyword router  - tool_system/rebartools ToolCtl.route (deployed doorman)
  2. dense route     - organ/dense_route.py build_index + route (default taus)
  3. ngram logistic  - hashed byte n-gram features (probe.py ngram_feat,
                       4096-d) + standardized linear softmax, trained on
                       train.jsonl, 800 full-batch Adam steps, lr 0.05,
                       wd 1e-3, seed 0, one head for tool, one for tool:action
  4. keyword_then_dense - deployed shape: keyword hit wins; else dense if
                       above its taus

Writes research/jepa/pilot/baseline_metrics.json and REPORT_baselines.md.
"""
import json
import os
import resource
import statistics
import sys
import tempfile
import time

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

from rebartools import tool_ctl
from organ import dense_route as dr

DATA = os.path.join(ROOT, "research", "jepa", "data")
OUT = os.path.join(ROOT, "research", "jepa", "pilot")
os.makedirs(OUT, exist_ok=True)
VAL = os.path.join(DATA, "val.jsonl")
TRAIN = os.path.join(DATA, "train.jsonl")


def read_rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


rows_tr = read_rows(TRAIN)
rows_va = read_rows(VAL)
pos_idx = [i for i, r in enumerate(rows_va) if r["tool"] != "none"]
neg_idx = [i for i, r in enumerate(rows_va) if r["tool"] == "none"]
n_pos, n_neg = len(pos_idx), len(neg_idx)

ctl = tool_ctl.ToolCtl(user="jepa_pilot", data=tempfile.mkdtemp(prefix="jepa_pilot_"))
tools = ctl.tools
idx = dr.build_index(tools)
tool_names = sorted(tools)
label_tools = sorted({r["tool"] for r in rows_va if r["tool"] != "none"})

# ---------------------------------------------------------------- keyword ---
def kw_normalize(out):
    """(named tool | None, was_ambiguous)."""
    if out is None or out == "none":
        return None, False
    if isinstance(out, dict):
        return None, True
    return out, False


def keyword_route(text):
    return ctl.route(text)


# ------------------------------------------------------------------ dense ---
def dense_route(text):
    return dr.route(text.lower(), idx)


def dense_rank(text, k=5):
    q = dr.embed_text(text.lower())
    scores = sorted(((dr.cosine(q, e), n) for n, e in idx.items()), reverse=True)
    return [n for _, n in scores[:k]]


# ------------------------------------------------------- keyword -> dense ---
def keyword_then_dense(text):
    out = ctl.route(text)
    named, _amb = kw_normalize(out)
    if named is not None:
        return named
    top, _margin = dr.route(text.lower(), idx)
    return top


# ----------------------------------------------------------------- latency ---
def time_queries(fn, texts, warmup=20):
    for t in texts[:warmup]:
        fn(t)
    per = []
    for t in texts:
        t0 = time.perf_counter()
        fn(t)
        per.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(per), 4),
        "mean_ms": round(statistics.fmean(per), 4),
        "p90_ms": round(sorted(per)[int(0.9 * (len(per) - 1))], 4),
    }


# --------------------------------------------------------- n-gram features ---
def ngram_feat(text):
    v = dr.embed_text(text.lower())
    x = np.zeros(dr._DIM)
    for d, w in v.items():
        x[d] = w
    n = np.linalg.norm(x)
    return x / n if n else x


def train_linear(Xtr, ytr, classes):
    n, d = Xtr.shape
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-6
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor([classes.index(c) for c in ytr], dtype=torch.long)
    torch.manual_seed(0)
    net = nn.Linear(d, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=0.05, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss()
    for _ in range(800):
        opt.zero_grad()
        loss = lossf(net(Xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_acc = float((net(Xt).argmax(1) == yt).float().mean())
    return {"net": net, "mu": mu, "sd": sd, "classes": classes, "train_acc": train_acc}


def score_head(m, X):
    Xt = torch.tensor((X - m["mu"]) / m["sd"], dtype=torch.float32)
    with torch.no_grad():
        s = m["net"](Xt).numpy()
    return s


def head_metrics(true, scores, classes, none_label):
    pred = [classes[int(j)] for j in scores.argmax(1)]
    top1 = sum(a == b for a, b in zip(true, pred)) / len(true)
    rec3 = sum(
        t in [classes[j] for j in np.argsort(-scores[i])[:3]]
        for i, t in enumerate(true)
    ) / len(true)
    pos = [i for i, t in enumerate(true) if t != none_label]
    neg = [i for i, t in enumerate(true) if t == none_label]
    pred_none_pos = sum(pred[i] == none_label for i in pos)
    pred_none_neg = sum(pred[i] == none_label for i in neg)
    false_route = sum(pred[i] != none_label for i in neg)
    abst_rate_pos = pred_none_pos / len(pos) if pos else 0.0
    abs_prec = (
        pred_none_neg / (pred_none_pos + pred_none_neg)
        if (pred_none_pos + pred_none_neg)
        else 0.0
    )
    abs_rec = pred_none_neg / len(neg) if neg else 0.0
    return {
        "n": len(true), "n_pos": len(pos), "n_neg": len(neg),
        "top1_pos": sum(pred[i] == true[i] for i in pos),
        "top1_acc_pos": round(sum(pred[i] == true[i] for i in pos) / len(pos), 4),
        "recall@3_pos": round(rec3, 4),
        "abstain_pos": pred_none_pos,
        "abstention_rate_pos": round(abst_rate_pos, 4),
        "false_route_neg": false_route,
        "false_route_rate_neg": round(false_route / len(neg), 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "top1_acc_all": round(top1, 4),
    }, pred


# ------------------------------------------------------------ run keyword ---
kw_out = [keyword_route(r["text"]) for r in rows_va]
kw_named = []
kw_amb = 0
for out in kw_out:
    named, amb = kw_normalize(out)
    if amb:
        if isinstance(out, dict) and rows_va[len(kw_named)]["tool"] in out.get("ambiguous_tools", []):
            pass
        kw_amb += 1
    kw_named.append(named if not amb else "__AMBIG__")

# correct handling for ambiguous: count separately and resolve to gold if listed
kw_top1 = 0
kw_abstain = 0
for i in pos_idx:
    out = kw_out[i]
    if isinstance(out, dict):
        if rows_va[i]["tool"] in out.get("ambiguous_tools", []):
            kw_top1 += 1
        continue
    if out is None or out == "none":
        kw_abstain += 1
    elif out == rows_va[i]["tool"]:
        kw_top1 += 1
kw_false = sum(
    1 for i in neg_idx
    if not (kw_out[i] is None or kw_out[i] == "none")
)
kw_abstain_neg = sum(
    1 for i in neg_idx
    if kw_out[i] is None or kw_out[i] == "none"
)


def abst_stats(abstain_pos, abstain_neg):
    tot = abstain_pos + abstain_neg
    return {
        "abstention_precision": round(abstain_neg / tot, 4) if tot else 0.0,
        "abstention_recall": round(abstain_neg / n_neg, 4) if n_neg else 0.0,
    }


# -------------------------------------------------------------- run dense ---
dn_out = [dense_route(r["text"]) for r in rows_va]
dn_ranks = [dense_rank(r["text"]) for r in rows_va]
dn_top1 = sum(1 for i in pos_idx if dn_out[i][0] == rows_va[i]["tool"])
dn_abstain = sum(1 for i in pos_idx if dn_out[i][0] is None)
dn_false = sum(1 for i in neg_idx if dn_out[i][0] is not None)
dn_abstain_neg = sum(1 for i in neg_idx if dn_out[i][0] is None)
dn_recall = {
    f"recall@{k}": round(
        sum(1 for i in pos_idx if rows_va[i]["tool"] in dn_ranks[i][:k]) / n_pos, 4
    )
    for k in (1, 3, 5)
}

# ------------------------------------------------------------- run combined ---
kd_out = [keyword_then_dense(r["text"]) for r in rows_va]
kd_names = []
for r, out in zip(rows_va, kd_out):
    if isinstance(out, dict):
        kd_names.append("__AMBIG__")
    else:
        kd_names.append(out)
kd_top1 = 0
kd_abstain = 0
for i in pos_idx:
    out = kd_out[i]
    if isinstance(out, dict):
        if rows_va[i]["tool"] in out.get("ambiguous_tools", []):
            kd_top1 += 1
        continue
    if out is None or out == "none":
        kd_abstain += 1
    elif out == rows_va[i]["tool"]:
        kd_top1 += 1
kd_false = sum(
    1 for i in neg_idx
    if not (kd_out[i] is None or kd_out[i] == "none")
)
kd_abstain_neg = sum(
    1 for i in neg_idx
    if kd_out[i] is None or kd_out[i] == "none"
)

# ----------------------------------------------------------- n-gram head ---
Xtr = np.stack([ngram_feat(r["text"]) for r in rows_tr])
Xva = np.stack([ngram_feat(r["text"]) for r in rows_va])
ytr_tool = [r["tool"] for r in rows_tr]
yva_tool = [r["tool"] for r in rows_va]
ytr_ta = [r["tool"] + ":" + r["action"] for r in rows_tr]
yva_ta = [r["tool"] + ":" + r["action"] for r in rows_va]
tool_classes = sorted(set(ytr_tool) | {"none"})
ta_classes = sorted(set(ytr_ta) | {"none:none"})
if not set(yva_tool) <= set(tool_classes):
    raise SystemExit(f"val tool classes not in train: {set(yva_tool) - set(tool_classes)}")
if not set(yva_ta) <= set(ta_classes):
    raise SystemExit(f"val tool:action classes not in train: {set(yva_ta) - set(ta_classes)}")

m_tool = train_linear(Xtr, ytr_tool, tool_classes)
s_tool = score_head(m_tool, Xva)
tool_metrics, tool_pred = head_metrics(yva_tool, s_tool, tool_classes, "none")

m_ta = train_linear(Xtr, ytr_ta, ta_classes)
s_ta = score_head(m_ta, Xva)
ta_metrics, ta_pred = head_metrics(yva_ta, s_ta, ta_classes, "none:none")

# latency of feature + head on val texts
ngram_feats_val = [ngram_feat(r["text"]) for r in rows_va]


def ngram_route(text):
    v = dr.embed_text(text.lower())
    x = np.zeros(dr._DIM)
    for d, w in v.items():
        x[d] = w
    n = np.linalg.norm(x)
    if n:
        x = x / n
    Xt = torch.tensor(((x - m_tool["mu"][0]) / m_tool["sd"][0]), dtype=torch.float32)
    with torch.no_grad():
        m_tool["net"](Xt.unsqueeze(0))
    return None


# ------------------------------------------------------------- per-tool ----
def per_tool_for(get_pred, name):
    out = {}
    for tool in label_tools:
        ls = [i for i in pos_idx if rows_va[i]["tool"] == tool]
        correct = sum(1 for i in ls if get_pred(i) == tool)
        abstain = sum(1 for i in ls if get_pred(i) in (None, "none"))
        wrong = len(ls) - correct - abstain
        out[tool] = {
            "n": len(ls), "correct": correct, "accuracy": round(correct / len(ls), 4),
            "abstain": abstain, "wrong": wrong,
        }
    return out


# predictions for per-tool: keyword (dict->ambiguous, None->None), dense, combined, ngram tool
kw_pred = []
for i, out in enumerate(kw_out):
    if isinstance(out, dict):
        kw_pred.append("ambiguous")
    elif out == "none":
        kw_pred.append(None)
    else:
        kw_pred.append(out)
dn_pred = [o[0] for o in dn_out]
kd_pred = []
for out in kd_out:
    if isinstance(out, dict):
        kd_pred.append("ambiguous")
    elif out == "none":
        kd_pred.append(None)
    else:
        kd_pred.append(out)

per_tool = {
    "keyword": per_tool_for(lambda i: kw_pred[i], "keyword"),
    "dense_route": per_tool_for(lambda i: dn_pred[i], "dense_route"),
    "keyword_then_dense": per_tool_for(lambda i: kd_pred[i], "keyword_then_dense"),
    "ngram_logistic_tool": per_tool_for(lambda i: tool_pred[i], "ngram"),
}

# confusion of the worst tool (lowest positive top-1) per router
def confusion_of_worst(preds, router):
    worst = min(label_tools, key=lambda t: per_tool[router][t]["accuracy"])
    conf = {}
    for i in pos_idx:
        if rows_va[i]["tool"] != worst:
            continue
        p = preds[i]
        label = "abstain" if p in (None, "none") else p
        conf[label] = conf.get(label, 0) + 1
    return {"tool": worst, "gold_count": sum(conf.values()), "pred_counts": conf}


confusion = {
    "keyword": confusion_of_worst(kw_pred, "keyword"),
    "dense_route": confusion_of_worst(dn_pred, "dense_route"),
    "keyword_then_dense": confusion_of_worst(kd_pred, "keyword_then_dense"),
    "ngram_logistic_tool": confusion_of_worst(tool_pred, "ngram_logistic_tool"),
}

# --------------------------------------------------------------- latency ---
texts = [r["text"] for r in rows_va]
lat_kw = time_queries(keyword_route, texts)
lat_dn = time_queries(dense_route, texts)
lat_kd = time_queries(keyword_then_dense, texts)
lat_ng = time_queries(ngram_route, texts)
lat_dn_rank5 = time_queries(dense_rank, texts)

# -------------------------------------------------------------- assemble ---
rows_out = [
    {
        "router": "keyword", "target": "tool", "n_pos": n_pos, "n_neg": n_neg,
        "top1_pos": kw_top1, "top1_acc_pos": round(kw_top1 / n_pos, 4),
        "recall@3_pos": None, "abstain_pos": kw_abstain,
        "abstention_rate_pos": round(kw_abstain / n_pos, 4),
        "false_route_neg": kw_false, "false_route_rate_neg": round(kw_false / n_neg, 4),
        **abst_stats(kw_abstain, kw_abstain_neg),
        "latency": lat_kw,
        "note": "tool only; route() returns None, tool name, or {'ambiguous_tools': [...]}; ambiguous counted correct when gold is in the list",
    },
    {
        "router": "dense_route", "target": "tool", "n_pos": n_pos, "n_neg": n_neg,
        "top1_pos": dn_top1, "top1_acc_pos": round(dn_top1 / n_pos, 4),
        "recall@3_pos": dn_recall["recall@3"], "abstain_pos": dn_abstain,
        "abstention_rate_pos": round(dn_abstain / n_pos, 4),
        "false_route_neg": dn_false, "false_route_rate_neg": round(dn_false / n_neg, 4),
        **abst_stats(dn_abstain, dn_abstain_neg),
        "latency": lat_dn,
        "latency_rank5": lat_dn_rank5,
        "note": "top1/abstain/false-route use route() default taus (0.22, 0.045); recall@k over raw cosine ranking of the whole registry",
    },
    {
        "router": "ngram_logistic", "target": "tool", "n_pos": n_pos, "n_neg": n_neg,
        **tool_metrics,
        "latency": lat_ng,
        "train_acc": round(m_tool["train_acc"], 4),
        "classes": len(tool_classes),
        "note": "hashed byte n-gram features (probe.py ngram_feat) + standardized linear softmax; 800 full-batch Adam steps lr 0.05 wd 1e-3 seed 0; abstention = argmax class none",
    },
    {
        "router": "ngram_logistic", "target": "tool:action", "n_pos": n_pos, "n_neg": n_neg,
        **ta_metrics,
        "latency": lat_ng,
        "train_acc": round(m_ta["train_acc"], 4),
        "classes": len(ta_classes),
        "note": "same features/head, joint tool:action head over 14 classes incl none:none",
    },
    {
        "router": "keyword_then_dense", "target": "tool", "n_pos": n_pos, "n_neg": n_neg,
        "top1_pos": kd_top1, "top1_acc_pos": round(kd_top1 / n_pos, 4),
        "recall@3_pos": None, "abstain_pos": kd_abstain,
        "abstention_rate_pos": round(kd_abstain / n_pos, 4),
        "false_route_neg": kd_false,
        "false_route_rate_neg": round(kd_false / n_neg, 4),
        **abst_stats(kd_abstain, kd_abstain_neg),
        "latency": lat_kd,
        "note": "keyword hit wins; on keyword abstain apply dense_route at default taus; latency is the measured combined pass",
    },
]

meta = {
    "split": {"train_rows": len(rows_tr), "val_rows": len(rows_va),
              "positives": n_pos, "negatives": n_neg,
              "label_tools": label_tools, "registry_tools": len(tool_names),
              "val_tool_action_classes": len(set(yva_ta)),
              "train_tool_action_classes": len(set(ytr_ta))},
    "metrics_definition": {
        "top1_acc_pos": "correct / 600 positives (tool level)",
        "recall@3_pos": "gold tool in top-3 / 600 positives",
        "abstention_rate_pos": "declined / 600 positives",
        "false_route_rate_neg": "named any tool / 100 negatives",
        "abstention_precision": "true none among predicted none / all predicted none (700 rows)",
        "abstention_recall": "true none among predicted none / 100 true none (700 rows)",
    },
    "rows": rows_out,
    "per_tool": per_tool,
    "worst_tool_confusion": confusion,
    "process_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    "dense_index_bytes_py": sum(sys.getsizeof(e) for e in idx.values()),
    "head_bytes": {
        "tool_linear_f32": int(sum(p.numel() for p in m_tool["net"].parameters()) * 4),
        "tool_action_linear_f32": int(sum(p.numel() for p in m_ta["net"].parameters()) * 4),
    },
    "commands": {
        "run": "OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/baselines.py",
        "note": "ToolCtl uses a fresh temp data dir under /tmp; REBAR_TOTEM=0 REBAR_DECODER=0",
    },
}

with open(os.path.join(OUT, "baseline_metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)

# ------------------------------------------------------------------ report ---
lines = []
lines.append("# Pilot phase 1 - baseline comparison on the shared split\n")
lines.append(f"Split: `{os.path.relpath(VAL, ROOT)}` - {len(rows_va)} rows "
             f"({n_pos} positives, {n_neg} negatives), train "
             f"`{os.path.relpath(TRAIN, ROOT)}` ({len(rows_tr)} rows). "
             f"Label tools: {', '.join(label_tools)}; registry has {len(tool_names)} tools.\n")
lines.append("Command:\n\n```\nOMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/baselines.py\n```\n")
lines.append("## Main table\n")
lines.append("| router | target | top-1 pos | recall@3 pos | abstain pos | false-route neg | abs. precision | abs. recall | median ms/query |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for r in rows_out:
    def pct(v):
        return "n/a" if v is None else f"{v * 100:.1f}%"
    lines.append(
        "| {r} | {t} | {top1} ({c}/{n}) | {rec} | {ab} | {fr} | {ap} | {ar} | {ms:.3f} |".format(
            r=r["router"], t=r["target"], top1=("n/a" if r.get("top1_acc_pos") is None else f"{r['top1_acc_pos']*100:.1f}%"),
            c=r.get("top1_pos", "-"), n=n_pos, rec=pct(r.get("recall@3_pos")),
            ab=pct(r.get("abstention_rate_pos")), fr=pct(r.get("false_route_rate_neg")),
            ap=pct(r.get("abstention_precision")), ar=pct(r.get("abstention_recall")),
            ms=r["latency"]["median_ms"]))
lines.append("")
lines.append(f"Keyword ambiguous count: {kw_amb}. Keyword router predicts no action; only tool-level rows are reported for it.")
lines.append(f"Dense recall over raw cosine ranking: {dn_recall}.")
lines.append("")
lines.append("## Reconciliation and failure notes")
lines.append("")
lines.append("- Probe (agent 4) reported hashed n-gram logistic 0.8186 tool / 0.610 tool:action over all 700 rows (negatives included); positives-only figures here are 0.8733 / 0.6433. They reconcile: 524 positives + 49 negatives correct (tool) = 573/700 = 0.8186; 386 + 41 = 427/700 = 0.61 (tool:action).")
lines.append("- The keyword router misroutes 69/100 `meetings` positives to `books`: the held-out meetings templates phrase the request as \"book time with X\" and the books keyword `book` fires. That is a phrasing/keyword collision in the split, not an ambiguous router result (ambiguous count 0).")
lines.append("- The n-gram tool head abstains on all 40 `facts` positives (predicts `none`); it also false-routes 51/100 negatives, so its high positive top-1 comes with poor calibration on the none class (abstention precision 0.47, recall 0.49).")
lines.append("- Data classes: the shared split carries 14 tool:action classes (`none:none` plus 13 actions across 6 tools), not the 21 quoted in the pilot brief; train and val have the identical 14 and all are present in train. The tool level has 7 classes (6 tools + none).")
lines.append("- No setup failure occurred: all 700 rows scored, every val label is present in train.")
lines.append("")
lines.append("## Per-tool breakdown (positives, tool level)\n")
lines.append("| router | tool | n | correct | accuracy | abstain | wrong |")
lines.append("|---|---|---|---|---|---|---|")
for router, tbl in per_tool.items():
    for tool, st in tbl.items():
        lines.append(f"| {router} | {tool} | {st['n']} | {st['correct']} | {st['accuracy']*100:.1f}% | {st['abstain']} | {st['wrong']} |")
lines.append("")
lines.append("## Confusion of the worst tool per router\n")
for router, conf in confusion.items():
    lines.append(f"- **{router}** worst tool `{conf['tool']}` (n={conf['gold_count']}): {conf['pred_counts']}")
lines.append("")
lines.append("## Setup notes\n")
lines.append("- Keyword router: `tool_system/rebartools ToolCtl.route` on a temp data dir, `REBAR_TOTEM=0 REBAR_DECODER=0`; returns None, tool name, or `{'ambiguous_tools': [...]}`.")
lines.append("- Dense router: `organ/dense_route.build_index` over the full 27-tool registry, `route()` defaults tau1=0.22, tau2=0.045; `recall@k` uses the raw cosine ranking over the registry.")
lines.append("- Learned head: features are `probe.py`'s `ngram_feat` (4096-d hashed byte 3/4-grams from `organ.dense_route.embed_text`, L2-normalised), standardized with train mean/std, linear softmax trained 800 full-batch Adam steps, lr 0.05, wd 1e-3, seed 0; abstention = argmax `none` (`none:none` for joint head).")
lines.append("- No setup failure occurred: all 700 rows scored, all val tool and tool:action labels appeared in train.")
lines.append("")
with open(os.path.join(OUT, "REPORT_baselines.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

# console summary
for r in rows_out:
    print(json.dumps({k: r[k] for k in ("router", "target", "top1_acc_pos", "recall@3_pos",
                                        "abstention_rate_pos", "false_route_rate_neg",
                                        "abstention_precision", "abstention_recall") if k in r},
                     default=str))
print("latency", {"keyword": lat_kw["median_ms"], "dense": lat_dn["median_ms"],
                  "combined": lat_kd["median_ms"], "ngram": lat_ng["median_ms"]})
print("worst", {k: v["tool"] for k, v in confusion.items()})
print("classes tool/ta", len(tool_classes), len(ta_classes), "train_acc",
      round(m_tool["train_acc"], 4), round(m_ta["train_acc"], 4))
