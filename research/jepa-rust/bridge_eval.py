"""Image -> text bridge test: CLIP zero-shot vs image-retrieval vs adapters.

Same CIFAR-10 split as IMAGE_ORGAN.md (seed 1234, 100 gallery / 50 query per class).
CPU only. See IMAGE_TEXT_BRIDGE_PREREG.md for the fixed rule.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

CIFAR = os.environ.get("CIFAR_DIR", "/data/agent-work/tmp/cifar/cifar-10-batches-py")
SEED = 1234
NG, NQ = 100, 50
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
PROMPTS = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a low resolution photo of a {}.",
    "a photo of a small {}.",
    "a photo of a {} on a plain background.",
]


def load_cifar_test():
    with open(os.path.join(CIFAR, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.array(d[b"labels"])
    return x, y


def split(y):
    rng = np.random.RandomState(SEED)
    gal, qry = [], []
    for c in range(10):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        gal.extend(idx[:NG])
        qry.extend(idx[NG:NG + NQ])
    return np.array(gal), np.array(qry)


def l2n(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def retrieval(gal, qry, yg, yq, name, secs):
    sim = l2n(gal) @ l2n(qry).T
    order = np.argsort(-sim, axis=0)
    top1 = float(np.mean(yg[order[0]] == yq))
    r5 = float(np.mean([yq[i] in yg[order[:5, i]] for i in range(len(yq))]))
    z = np.vstack([gal, qry])
    z = z - z.mean(0)
    cov = z.T @ z / len(z)
    pr = float(np.trace(cov) ** 2 / max((cov * cov).sum(), 1e-12))
    return dict(name=name, top1=round(top1, 4), recall5=round(r5, 4), dim=int(gal.shape[1]),
                participation_ratio=round(pr, 2), ms_per_image=round(1000 * secs / (len(gal) + len(qry)), 2))


def ridge_adapter(xg, yg, xq, yq, nclass=10, lam=1.0):
    mu, sd = xg.mean(0), xg.std(0) + 1e-8
    a = (xg - mu) / sd
    b = (xq - mu) / sd
    a1 = np.hstack([a, np.ones((len(a), 1))])
    b1 = np.hstack([b, np.ones((len(b), 1))])
    y = np.eye(nclass)[yg]
    w = np.linalg.solve(a1.T @ a1 + lam * np.eye(a1.shape[1]), a1.T @ y)
    pred = (b1 @ w).argmax(1)
    return float(np.mean(pred == yq))


def text_prototypes(emb_t, nclass=10):
    return l2n(emb_t.reshape(nclass, -1, emb_t.shape[-1]).mean(1))


def main():
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(16)
    x, y = load_cifar_test()
    gal, qry = split(y)
    xg, yg, xq, yq = x[gal], y[gal], x[qry], y[qry]
    rows = []

    # ---- CLIP ----
    import open_clip
    from PIL import Image
    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu"
    )
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    print(f"clip load {time.time() - t0:.1f}s", file=sys.stderr)

    def clip_images(imgs):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 64):
                b = torch.stack([preprocess(Image.fromarray(im)) for im in imgs[i:i + 64]])
                out.append(F.normalize(model.encode_image(b).float(), dim=-1).numpy())
        return np.concatenate(out)

    t0 = time.time()
    eg = clip_images(xg)
    tq = time.time()
    eq = clip_images(xq)
    secs = time.time() - t0
    print(f"clip gallery {tq - t0:.1f}s query {time.time() - tq:.1f}s", file=sys.stderr)

    prompts = [p.format(c) for c in CLASSES for p in PROMPTS]
    with torch.no_grad():
        tf = F.normalize(model.encode_text(tok(prompts)).float(), dim=-1).numpy()
    protos = text_prototypes(tf, len(CLASSES))

    zs = l2n(eq) @ protos.T
    zs_all = l2n(np.vstack([eg, eq])) @ protos.T
    zs_order = np.argsort(-zs, axis=1)
    zs5 = float(np.mean([yq[i] in zs_order[i, :5] for i in range(len(yq))]))
    rows.append(dict(name="clip_zero_shot_text", top1=round(float(np.mean(zs.argmax(1) == yq)), 4),
                     recall5=round(zs5, 4), dim=int(protos.shape[1]),
                     participation_ratio=round(float(np.trace(np.cov(zs_all.T)) ** 2 / max((np.cov(zs_all.T) ** 2).sum(), 1e-12)), 2),
                     ms_per_image=round(1000 * secs / (len(eg) + len(eq)), 2)))
    rows.append(retrieval(eg, eq, yg, yq, "clip_image_retrieval", secs))
    rows.append(dict(name="clip_adapter_sup", top1=round(ridge_adapter(eg, yg, eq, yq), 4),
                     recall5=None, dim=384, participation_ratio=None, ms_per_image=None))

    # ---- DINOv3 for the adapter comparison ----
    if "--no-dinov3" not in sys.argv:
        import timm
        t0 = time.time()
        dm = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True)
        dm.eval()
        dcfg = timm.data.resolve_data_config({}, model=dm)
        dtr = timm.data.create_transform(**dcfg)
        print(f"dinov3 load {time.time() - t0:.1f}s", file=sys.stderr)

        def dino_images(imgs):
            out = []
            with torch.no_grad():
                for i in range(0, len(imgs), 64):
                    b = torch.stack([dtr(Image.fromarray(im)) for im in imgs[i:i + 64]])
                    out.append(dm(b).float().numpy())
            return np.concatenate(out)

        t0 = time.time()
        dg = dino_images(xg)
        tq = time.time()
        dq = dino_images(xq)
        dsecs = time.time() - t0
        print(f"dinov3 gallery {tq - t0:.1f}s query {time.time() - tq:.1f}s", file=sys.stderr)
        rows.append(retrieval(dg, dq, yg, yq, "dinov3_image_retrieval", dsecs))
        rows.append(dict(name="dinov3_adapter_sup", top1=round(ridge_adapter(dg, yg, dq, yq), 4),
                         recall5=None, dim=384, participation_ratio=None, ms_per_image=None))
        np.savez(os.environ.get("EMB_OUT", "/data/agent-work/tmp/bridge_emb.npz"),
                 clip_g=eg, clip_q=eq, dino_g=dg, dino_q=dq, yg=yg, yq=yq)

    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
