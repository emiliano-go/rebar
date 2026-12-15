"""Probe zero-shot spec matching variants on the frozen decoder hidden feature."""
import json, os, sys, time, collections
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import organ.spec_route as sr

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "probe_cache.npz")
rows = [json.loads(l) for l in open(os.path.join(ROOT, "research/jepa/data/train.jsonl"))]
pos = [r for r in rows if r["tool"] != "none"][:250]
neg = [r for r in rows if r["tool"] == "none"][:50]
sel = pos + neg
tools_all = sr._default_tools()
trained = sorted({r["tool"] for r in rows if r["tool"] != "none"})

def spec_pieces(name, spec, kinds):
    """kinds subset: name, desc, keys, nouns, phrasing, fields"""
    out = []
    if "name" in kinds:
        out.append(("name", str(name).replace("_", " ")))
    if "desc" in kinds and spec.get("description"):
        out.append(("desc", str(spec["description"])))
    if "keys" in kinds:
        for key in ("keywords", "strong_keywords"):
            vals = spec.get(key)
            if isinstance(vals, (list, tuple)):
                out.append(("keys", " ".join(str(v) for v in vals)))
    if "nouns" in kinds:
        nouns = spec.get("nouns")
        if isinstance(nouns, dict):
            for vals in nouns.values():
                if isinstance(vals, (list, tuple)):
                    out.append(("nouns", " ".join(str(v) for v in vals)))
    if "phrasing" in kinds:
        phr = spec.get("phrasing")
        if isinstance(phr, list):
            for item in phr:
                if isinstance(item, (list, tuple)) and item:
                    out.append(("phrasing", str(item[0]).replace("{", " ").replace("}", " ")))
                    if len(item) > 1 and isinstance(item[1], dict):
                        for v in item[1].values():
                            out.append(("phrasing", str(v).replace("{", " ").replace("}", " ")))
    if "fields" in kinds:
        f = spec.get("fields")
        if isinstance(f, dict):
            out.append(("fields", " ".join(str(k) for k in f)))
    return out

def load_or_build():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["qfeats"], z["qkeep"].tolist(), {k: z[k].tolist() for k in ("spec_tool", "spec_kind", "spec_feat")}
    state = sr._ensure_locked()
    # query features
    norms = [sr.normalize_text(r["text"]) for r in sel]
    qf, keep = [], []
    for i in range(0, len(norms), 16):
        batch = norms[i:i+16]
        idxs = [j for j, b in enumerate(batch) if b and not sr._text_too_short(b) and not sr._text_too_long(b) and not sr._negated(b)]
        fs = sr._features_locked(state, [batch[j] for j in idxs]) if idxs else []
        qf.extend(fs); keep.extend(i + j for j in idxs)
    qfeats = np.stack(qf)
    # spec chunk features for all tools, all kinds; plus kind-tagged chunks
    jobs, kinds, texts = [], [], []
    for name in sorted(tools_all):
        # combined chunks (whole spec) tagged "all"
        for ch in sr._chunks(sr._spec_text(name, tools_all[name])):
            n = sr.normalize_text(ch)
            if n:
                jobs.append(name); kinds.append("all"); texts.append(n)
        for kind, txt in spec_pieces(name, tools_all[name], ("name", "desc", "keys", "nouns", "phrasing", "fields")):
            for ch in sr._chunks(txt):
                n = sr.normalize_text(ch)
                if n:
                    jobs.append(name); kinds.append(kind); texts.append(n)
    t0 = time.time()
    feats = sr._features_locked(state, texts)
    print("spec chunks", len(texts), "%.1fs" % (time.time() - t0))
    np.savez(CACHE, qfeats=qfeats, qkeep=np.array(keep), spec_tool=np.array(jobs),
             spec_kind=np.array(kinds), spec_feat=np.array(feats, dtype=np.float32))
    return qfeats, keep, {"spec_tool": jobs, "spec_kind": kinds, "spec_feat": feats}

qfeats, keep, specs = load_or_build()
keep_rows = [sel[i] for i in keep]
spec_tool = list(specs["spec_tool"]); spec_kind = list(specs["spec_kind"])
spec_feat = np.array(specs["spec_feat"], dtype=np.float64)
print("queries", len(qfeats), "spec chunks", len(spec_tool))

def feat_view(F, view):
    if view == "last": return F[:, :128]
    if view == "mean": return F[:, 128:]
    return F

def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)

def evaluate(label, view, kinds, scorer, center, tools=trained):
    mask = np.array([k in kinds for k in spec_kind])
    tool_to_feats = collections.defaultdict(list)
    for t, f in zip(np.array(spec_tool)[mask], spec_feat[mask]):
        tool_to_feats[t].append(f)
    Q = feat_view(qfeats, view); Qc = None
    if center == "spec":
        allf = np.stack([f for fs in tool_to_feats.values() for f in fs])
        mu = feat_view(allf, view).mean(0)
        Qc = Q - mu
        tv = {}
        for t in tools:
            if t not in tool_to_feats: continue
            X = feat_view(np.stack(tool_to_feats[t]), view) - mu
            tv[t] = X
    else:
        Qc = Q
        tv = {}
        for t in tools:
            if t not in tool_to_feats: continue
            tv[t] = feat_view(np.stack(tool_to_feats[t]), view)
    names = np.array(sorted(tv))
    if scorer == "mean":
        V = np.stack([tv[n].mean(0) for n in names])
        V = unit(V); sc = unit(Qc) @ V.T
    else:
        # max over chunk cosine (SimCSE-like maxsim)
        sc = np.full((len(Qc), len(names)), -1.0)
        Qu = unit(Qc)
        for j, n in enumerate(names):
            C = unit(tv[n])
            sc[:, j] = (Qu @ C.T).max(1)
    order = np.argsort(-sc, axis=1)
    top = order[:, 0]; second = order[:, 1]
    top1 = names[top]
    margins = sc[np.arange(len(sc)), top] - sc[np.arange(len(sc)), second]
    topsc = sc[np.arange(len(sc)), top]
    pos_idx = [i for i, r in enumerate(keep_rows) if r["tool"] != "none"]
    neg_idx = [i for i, r in enumerate(keep_rows) if r["tool"] == "none"]
    acc = sum(1 for i in pos_idx if top1[i] == keep_rows[i]["tool"]) / len(pos_idx)
    print("%-48s acc %.2f pos_cos %.3f neg_cos %.3f margin_pos %.3f margin_neg %.3f" % (
        label, acc, np.median(topsc[pos_idx]), np.median(topsc[neg_idx]),
        np.median(margins[pos_idx]), np.median(margins[neg_idx])))
    return acc

for view in ("concat", "last", "mean"):
    for center in ("spec",):
        evaluate(f"all-chunks mean maxsim={False} {view} center={center}", view, {"all"}, "mean", center)
        evaluate(f"all-chunks maxsim {view} center={center}", view, {"all"}, "max", center)
        for ks in ({"phrasing"}, {"phrasing", "name"}, {"name", "desc", "keys"}, {"name", "desc", "keys", "phrasing"}):
            evaluate(f"{sorted(ks)} mean {view} center={center}", view, ks, "mean", center)
