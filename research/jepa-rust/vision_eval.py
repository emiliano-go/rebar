"""Minimal image-embedding retrieval test for the Rebar image-organ question.

Frozen pretrained vision encoder (DINOv3/DINOv2 ViT-S if available) vs two simple
baselines on CIFAR-10 test images. See IMAGE_ORGAN_PREREG.md for the fixed rule.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

CIFAR = os.environ.get("CIFAR_DIR", "/data/agent-work/tmp/cifar/cifar-10-batches-py")
SEED = 1234
N_GALLERY_PER_CLASS = 100
N_QUERY_PER_CLASS = 50


def load_cifar_test():
    with open(os.path.join(CIFAR, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC uint8
    y = np.array(d[b"labels"])
    return x, y


def pick_split(y):
    rng = np.random.RandomState(SEED)
    gal, qry = [], []
    for c in range(10):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        gal.extend(idx[:N_GALLERY_PER_CLASS])
        qry.extend(idx[N_GALLERY_PER_CLASS:N_GALLERY_PER_CLASS + N_QUERY_PER_CLASS])
    return np.array(gal), np.array(qry)


def pixel_features(x):
    return x.reshape(len(x), -1).astype(np.float32) / 255.0


def color_hist(x, bins=8):
    feats = []
    for img in x:
        h = []
        for ch in range(3):
            hist, _ = np.histogram(img[:, :, ch], bins=bins, range=(0, 256))
            h.append(hist.astype(np.float32))
        h = np.concatenate(h)
        feats.append(h / (h.sum() + 1e-8))
    return np.stack(feats)


def l2n(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def metrics(emb, gal_labels, qry_labels, name, secs):
    e = l2n(emb)
    sim = e[: len(gal_labels)] @ e[len(gal_labels):].T  # gallery x query
    order = np.argsort(-sim, axis=0)
    top1 = float(np.mean(gal_labels[order[0]] == qry_labels))
    r5 = float(np.mean([qry_labels[i] in gal_labels[order[:5, i]] for i in range(len(qry_labels))]))
    g = e[: len(gal_labels)]
    q = e[len(gal_labels):]
    same, diff = [], []
    for i in range(len(qry_labels)):
        s = q[i] @ g.T
        m = gal_labels == qry_labels[i]
        same.append(s[m].mean())
        diff.append(s[~m].mean())
    # participation ratio of the combined embeddings
    z = emb - emb.mean(0, keepdims=True)
    cov = z.T @ z / len(z)
    tr = np.trace(cov)
    fro = float((cov * cov).sum())
    pr = float(tr * tr / max(fro, 1e-12))
    return dict(
        name=name,
        top1=round(top1, 4),
        recall5=round(r5, 4),
        same_cos=round(float(np.mean(same)), 4),
        diff_cos=round(float(np.mean(diff)), 4),
        dim=int(emb.shape[1]),
        participation_ratio=round(pr, 2),
        secs=round(secs, 2),
        ms_per_image=round(1000.0 * secs / len(emb), 2),
    )


def main():
    x, y = load_cifar_test()
    gal, qry = pick_split(y)
    xg, yg = x[gal], y[gal]
    xq, yq = x[qry], y[qry]

    rows = []

    t0 = time.time()
    f = pixel_features(xg)
    fq = pixel_features(xq)
    rows.append(metrics(np.vstack([f, fq]), yg, yq, "raw32x32_pixels", time.time() - t0))

    t0 = time.time()
    h = color_hist(xg)
    hq = color_hist(xq)
    rows.append(metrics(np.vstack([h, hq]), yg, yq, "color_hist8", time.time() - t0))

    import torch
    import timm

    torch.set_num_threads(int(os.environ.get("NTHREADS", "16")))
    candidates = [
        ("vit_small_patch16_dinov3.lvd1689m", {}),
        ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224, "dynamic_img_size": True}),
        ("resnet18", {}),
    ]
    model = None
    used = None
    for name, kw in candidates:
        try:
            model = timm.create_model(name, pretrained=True, **kw)
            used = name
            break
        except Exception as e:  # noqa: BLE001
            print(f"encoder {name} unavailable: {type(e).__name__}: {e}", file=sys.stderr)
    if model is None:
        print("NO_ENCODER", file=sys.stderr)
        return 1
    model.eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**data_cfg)
    print(f"encoder={used} input={data_cfg['input_size']} mean={data_cfg['mean']}", file=sys.stderr)

    from PIL import Image
    import torch

    def embed(imgs):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 64):
                batch = torch.stack(
                    [transform(Image.fromarray(im)) for im in imgs[i:i + 64]]
                )
                if hasattr(model, "forward_features") and "resnet" in used:
                    feat = model.forward_features(batch).mean(dim=(2, 3))
                else:
                    feat = model(batch)
                out.append(feat.float().numpy())
        return np.concatenate(out)

    t0 = time.time()
    eg = embed(xg)
    tq = time.time()
    eq = embed(xq)
    secs = time.time() - t0
    print(f"embed gallery {tq - t0:.2f}s query {time.time() - tq:.2f}s", file=sys.stderr)
    rows.append(metrics(np.vstack([eg, eq]), yg, yq, f"encoder:{used}", secs))

    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
