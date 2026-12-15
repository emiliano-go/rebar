"""Agent 4 probe: does the 3M byte decoder's hidden state carry routing signal?

Loads models/rebar-intent-v3d.pt, pools the pre-norm last-layer hidden state
over the prompt bytes (mean) and at the final position, trains linear
(single-layer softmax) and MLP heads for tool / tool+action, and compares
against the hashed n-gram dense router baseline (organ/dense_route.py) on the
shared split research/jepa/data/{train,val}.jsonl.

Features are cached in features.npz so the 3M model only runs once.
"""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "model"))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

from loader import load_arm
from organ import dense_route as dr

EOT = 256
TOOL_PREFIX = list(b"\ntool> ")
DATA = os.path.join(REPO, "research", "jepa", "data")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "features.npz")


def read_rows(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Capture:
    def __init__(self, model):
        self.h = None
        self.handle = model.norm.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.h = inp[0].detach()

    def close(self):
        self.handle.remove()


def embed(model, cap, text):
    ids = torch.tensor([[EOT] + list(bytes(text, "utf-8")) + TOOL_PREFIX], dtype=torch.long)
    with torch.no_grad():
        model(ids)
    h = cap.h[0]  # (T, 128), pre-norm residual stream before the output head
    return h.mean(dim=0).numpy().astype(np.float64), h[-1].numpy().astype(np.float64)


def train_head(X, y, classes, hidden=None, steps=800, lr=0.05, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    n, d = X.shape
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor([classes.index(c) for c in y], dtype=torch.long)
    if hidden:
        net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, len(classes)))
    else:
        net = nn.Linear(d, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(net(Xt), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_acc = float((net(Xt).argmax(1) == yt).float().mean())
    return {"net": net, "mu": mu, "sd": sd, "classes": classes, "train_acc": train_acc}


def predict(m, X):
    Xt = torch.tensor((X - m["mu"]) / m["sd"], dtype=torch.float32)
    with torch.no_grad():
        s = m["net"](Xt).numpy()
    return s, [m["classes"][i] for i in s.argmax(1)]


def metrics(true, pred, scores, classes, none_label="none"):
    n = len(true)
    top1 = sum(a == b for a, b in zip(true, pred)) / n
    k = 3
    rec = 0.0
    for i, t in enumerate(true):
        order = [classes[j] for j in np.argsort(-scores[i])[:k]]
        rec += t in order
    rec /= n
    pred_none = [i for i, p in enumerate(pred) if p == none_label]
    abs_prec = (sum(true[i] == none_label for i in pred_none) / len(pred_none)) if pred_none else 0.0
    none_total = sum(t == none_label for t in true)
    abs_rec = (sum(true[i] == none_label for i in pred_none) / none_total) if none_total else 0.0
    return {
        "n": n,
        "top1": round(top1, 4),
        "recall@3": round(rec, 4),
        "abstention_pred_rate": round(len(pred_none) / n, 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
    }


def rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def ngram_feat(text):
    v = dr.embed_text(text.lower())
    x = np.zeros(dr._DIM)
    for d, w in v.items():
        x[d] = w
    n = np.linalg.norm(x)
    return x / n if n else x


def main():
    t_start = time.time()
    train = read_rows("train.jsonl")
    val = read_rows("val.jsonl")
    print(f"rows train={len(train)} val={len(val)}", flush=True)
    result = {"split": {"source": "research/jepa/data", "train": len(train), "val": len(val)}}

    rss0 = rss_mb()
    model, ck = load_arm(os.path.join(REPO, "models", "rebar-intent-v3d.pt"))
    model.eval()
    param_bytes = sum(p.numel() for p in model.parameters()) * 4
    result["model"] = {
        "params": sum(p.numel() for p in model.parameters()),
        "param_mb_f32": round(param_bytes / 1e6, 2),
        "rss_before_load_mb": rss0,
        "rss_after_load_mb": rss_mb(),
    }

    if os.path.exists(CACHE):
        z = np.load(CACHE)
        Xtr_mean, Xtr_last, Xva_mean, Xva_last = (
            z["Xtr_mean"], z["Xtr_last"], z["Xva_mean"], z["Xva_last"])
        print("loaded cached features", Xtr_mean.shape, Xva_mean.shape, flush=True)
        cs = json.load(open(os.path.join(HERE, "cache_meta.json")))
        if cs["train"] != len(train) or cs["val"] != len(val):
            print("WARNING: cache shape/vals differ from current split", cs, flush=True)
    else:
        cap = Capture(model)

        def embed_all(rows, tag):
            t0 = time.time()
            means, lasts = [], []
            for r in rows:
                m, l = embed(model, cap, r["text"])
                means.append(m)
                lasts.append(l)
            dt = time.time() - t0
            print(f"embedded {tag}: {len(rows)} in {dt:.1f}s ({1000*dt/len(rows):.2f} ms/text)", flush=True)
            return np.stack(means), np.stack(lasts)

        Xtr_mean, Xtr_last = embed_all(train, "train")
        Xva_mean, Xva_last = embed_all(val, "val")
        cap.close()
        np.savez(CACHE, Xtr_mean=Xtr_mean, Xtr_last=Xtr_last, Xva_mean=Xva_mean, Xva_last=Xva_last)
        json.dump({"train": len(train), "val": len(val)}, open(os.path.join(HERE, "cache_meta.json"), "w"))

    ytr_tool = [r["tool"] for r in train]
    yva_tool = [r["tool"] for r in val]
    ytr_ta = [r["tool"] + ":" + r["action"] for r in train]
    yva_ta = [r["tool"] + ":" + r["action"] for r in val]
    tool_classes = sorted(set(ytr_tool) | {"none"})
    ta_classes = sorted(set(ytr_ta) | {"none:none"})
    result["classes"] = {"tool": tool_classes, "tool_action_count": len(ta_classes)}

    result["probes"] = {}
    for pool_name, Xtr, Xva in (("mean_hidden", Xtr_mean, Xva_mean), ("last_hidden", Xtr_last, Xva_last)):
        for target_name, ytr, yva, classes in (
            ("tool", ytr_tool, yva_tool, tool_classes),
            ("tool_action", ytr_ta, yva_ta, ta_classes),
        ):
            none_lab = "none:none" if target_name == "tool_action" else "none"
            lin = train_head(Xtr, ytr, classes, hidden=None)
            s, p = predict(lin, Xva)
            res_l = metrics(yva, p, s, classes, none_label=none_lab)
            mlp = train_head(Xtr, ytr, classes, hidden=64)
            s2, p2 = predict(mlp, Xva)
            res_m = metrics(yva, p2, s2, classes, none_label=none_lab)
            head_bytes_l = sum(pp.numel() for pp in lin["net"].parameters()) * 4
            head_bytes_m = sum(pp.numel() for pp in mlp["net"].parameters()) * 4
            result["probes"][f"{pool_name}|{target_name}"] = {
                "linear": res_l,
                "linear_train_acc": round(lin["train_acc"], 4),
                "linear_head_bytes": int(head_bytes_l),
                "mlp": res_m,
                "mlp_train_acc": round(mlp["train_acc"], 4),
                "mlp_head_bytes": int(head_bytes_m),
            }
            print(pool_name, target_name, "linear", res_l, "train_acc", round(lin["train_acc"], 3), flush=True)
            print(pool_name, target_name, "mlp", res_m, "train_acc", round(mlp["train_acc"], 3), flush=True)

    # ---- baseline: hashed n-gram dense router -----------------------------
    reg_file = os.path.join(REPO, "tool_system", "rebartools", "tools_registry.json")
    registry = json.load(open(reg_file))["tools"]
    label_tools = {"shopping", "expenses", "meetings", "meds", "books", "facts"}
    tools = {
        t["name"]: {"name": t["name"], "description": t.get("description", ""), "fields": t.get("fields", {})}
        for t in registry if t["name"] in label_tools
    }
    idx = dr.build_index(tools)
    names = sorted(tools)
    mats, route_pred = [], []
    for r in val:
        low = r["text"].lower()
        q = dr.embed_text(low)
        cos = [dr.cosine(q, idx[n]) for n in names]
        mats.append(cos)
        tool, margin = dr.route(low, idx)
        route_pred.append(tool if tool else "none")
    mat = np.array(mats)
    top1_rank = sum(names[j] == yva_tool[i] for i, j in enumerate(mat.argmax(1))) / len(val)
    top1_route = sum(a == b for a, b in zip(yva_tool, route_pred)) / len(val)
    rec = 0.0
    pos = sum(t != "none" for t in yva_tool)
    for i, t in enumerate(yva_tool):
        if t == "none":
            continue
        order = [names[j] for j in np.argsort(-mat[i])[:3]]
        rec += t in order
    rec /= pos
    pred_none = [i for i, p in enumerate(route_pred) if p == "none"]
    abs_prec = (sum(yva_tool[i] == "none" for i in pred_none) / len(pred_none)) if pred_none else 0.0
    result["dense_route"] = {
        "tools_in_index": names,
        "top1_tool_argmax": round(top1_rank, 4),
        "top1_route_with_thresholds": round(top1_route, 4),
        "recall@3_positives": round(rec, 4),
        "abstention_pred_rate": round(len(pred_none) / len(val), 4),
        "abstention_precision": round(abs_prec, 4),
    }
    print("dense_route", result["dense_route"], flush=True)

    # n-gram base + same linear/MLP head
    Ntr = np.stack([ngram_feat(r["text"]) for r in train])
    Nva = np.stack([ngram_feat(r["text"]) for r in val])
    result["ngram_heads"] = {}
    for target_name, ytr, yva, classes in (
        ("tool", ytr_tool, yva_tool, tool_classes),
        ("tool_action", ytr_ta, yva_ta, ta_classes),
    ):
        none_lab = "none:none" if target_name == "tool_action" else "none"
        lin = train_head(Ntr, ytr, classes, hidden=None)
        s, p = predict(lin, Nva)
        res_l = metrics(yva, p, s, classes, none_label=none_lab)
        mlp = train_head(Ntr, ytr, classes, hidden=64)
        s2, p2 = predict(mlp, Nva)
        res_m = metrics(yva, p2, s2, classes, none_label=none_lab)
        result["ngram_heads"][target_name] = {
            "linear": res_l, "linear_train_acc": round(lin["train_acc"], 4),
            "mlp": res_m, "mlp_train_acc": round(mlp["train_acc"], 4),
        }
        print("ngram", target_name, "linear", res_l, "mlp", res_m, flush=True)

    # ---- latency -----------------------------------------------------------
    sample = [r["text"] for r in val[:30]]
    cap = Capture(model)
    emb_ms = []
    for text in sample:
        t0 = time.perf_counter()
        _ = embed(model, cap, text)
        emb_ms.append((time.perf_counter() - t0) * 1000)
    cap.close()
    # head-only latency: 128x7 matvec
    lin = train_head(Xtr_mean, ytr_tool, tool_classes, hidden=None)
    Wt = torch.tensor(lin["net"].weight.detach().numpy().T, dtype=torch.float32)
    xt = torch.randn(1, Xtr_mean.shape[1])
    head_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = xt @ Wt
        head_ms.append((time.perf_counter() - t0) * 1000)
    dr_ms = []
    for text in sample[:20]:
        t0 = time.perf_counter()
        _ = dr.route(text.lower(), idx)
        dr_ms.append((time.perf_counter() - t0) * 1000)
    result["latency"] = {
        "embed_plus_head_ms_median": round(statistics.median(emb_ms), 3),
        "embed_plus_head_ms_p10_p90": [round(float(np.percentile(emb_ms, 10)), 3),
                                       round(float(np.percentile(emb_ms, 90)), 3)],
        "head_only_ms_median": round(statistics.median(head_ms), 4),
        "dense_route_ms_median": round(statistics.median(dr_ms), 4),
        "samples": len(sample),
    }
    result["rss_final_mb"] = rss_mb()
    result["wall_s"] = round(time.time() - t_start, 1)
    out = os.path.join(HERE, "probe_results.json")
    json.dump(result, open(out, "w"), indent=2)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
