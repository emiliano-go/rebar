"""Pair-retrieval add-on for the SupCon arm, same protocol as the JEPA arm."""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import supcon_jepa as S

torch.set_num_threads(1)


def recall_at_k(Xa, Xb, k=(1, 5)):
    A = Xa / (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-8)
    B = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-8)
    Sm = A @ B.T
    idx = np.argsort(-Sm, axis=1)
    out = {}
    for kk in k:
        out[kk] = float((idx[:, :kk] == np.arange(len(Xa))[:, None]).any(1).mean())
    return out


def main():
    rows = [json.loads(l) for l in open(os.path.join(REPO, "research/jepa/data/pairs_val.jsonl"))]
    rows = [r for r in rows if r["relation"] == "same_operation"]
    texts = sorted({r["text_a"] for r in rows} | {r["text_b"] for r in rows})
    cache = os.path.join(HERE, "emb_cache_pairs.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        X = z["X"]
        texts = list(z["texts"])
    else:
        t0 = time.time()
        model, ck, kw, pidx = S.T.load_model(S.CKPT, "cpu", use_index=False)
        model.eval()
        fake = [{"text": t} for t in texts]
        X = S.encode_rows(model, fake)
        np.savez(cache, X=X, texts=np.array(texts))
        print("embedded %d pair texts in %.1fs" % (len(texts), time.time() - t0))
    pos = {t: i for i, t in enumerate(texts)}
    ia = np.array([pos[r["text_a"]] for r in rows])
    ib = np.array([pos[r["text_b"]] for r in rows])
    d = S.embed_all()
    xtr, ytr = d["Xtr"], d["lab_tr"]
    ytr = np.array([l for l in ytr])
    c13 = {c: i for i, c in enumerate(sorted(set(ytr) - {"none.none"}))}
    keep = np.array([y != "none.none" for y in ytr])
    yi = np.array([c13[y] for y in ytr if y != "none.none"])
    out = {}
    out["frozen"] = recall_at_k(X[ia], X[ib])
    for temp in (0.05, 0.1, 0.2):
        head, ts, loss = S.train_supcon(xtr[keep], yi, temp)
        with torch.no_grad():
            Z = head(torch.from_numpy(X)).numpy()
        out["supcon_T%.2f" % temp] = recall_at_k(Z[ia], Z[ib])
        out.setdefault("train_s", {})["T%.2f" % temp] = ts
    json.dump(out, open(os.path.join(HERE, "pairs_metrics.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
