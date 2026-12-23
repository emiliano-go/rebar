#!/usr/bin/env python3
"""Cache frozen SigLIP2 features for the vision-head benchmarks.

Every head in this pillar is trained on top of a frozen encoder, so the
expensive forward pass runs once per image and the result is cached as an
``.npz`` under ``VISION_HEAD_CACHE`` (default: a tmp directory, never the
repository).  Both the pooled image embedding and, for VQA, the patch tokens
are saved from the same forward pass.

Usage:
    REBAR_VISION_MODEL=/path/to/vision-encoder \
        python bench/multibench/vision_features.py --datasets cifar100 imagenette

The datasets are the open releases already under ``multibench-data``; the
subsets are fixed by ``LIMITS`` so a rerun reproduces the same rows.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import tarfile
import time
from pathlib import Path

import numpy as np

DATA = Path("/data/agent-work/tmp/multibench-data")
CACHE = Path(os.environ.get("VISION_HEAD_CACHE", "/data/agent-work/tmp/vision-head-cache"))

# Fixed subsets: small enough for CPU extraction, large enough that a probe
# sees every class.  Change them only together with the reported numbers.
LIMITS = {
    "cifar100": {"train": 5000, "test": 1000},
    "imagenette": {"train": 800, "val": 400},
    "pope": {"n": 400},
    "vqav2": {"train": 500, "val": 250},
    "mmbench": {"n": 200},
}

IMAGENETTE_NAMES = {
    "n01440764": "tench",
    "n02102040": "english springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "french horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}


# --------------------------------------------------------------------------
# encoder
# --------------------------------------------------------------------------
_STATE = {"model": None, "preproc": None, "backend": None}


def load_encoder():
    """The local SigLIP2 encoder through the visual organ's own loader."""
    if _STATE["model"] is not None:
        return _STATE
    from organ.visual_organ import _load_local_clip

    backend, model, _tok, _dev, preproc = _load_local_clip()
    if backend is None or model is None or preproc is None:
        raise SystemExit(
            "no local vision encoder: set REBAR_VISION_MODEL to a local "
            "CLIP/SigLIP directory (offline)")
    _STATE.update(model=model, preproc=preproc, backend=backend)
    return _STATE


def _pixel_batch(images, preproc):
    import torch
    from PIL import Image

    w, h = int(preproc["width"]), int(preproc["height"])
    mean = np.asarray(preproc["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(preproc["std"], dtype=np.float32).reshape(1, 1, 3)
    rescale = float(preproc["rescale"])
    arrs = []
    for im in images:
        if not isinstance(im, Image.Image):
            im = Image.open(io.BytesIO(im)) if isinstance(im, (bytes, bytearray)) else Image.fromarray(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba)
        rgb = im.convert("RGB").resize((w, h), resample=Image.BICUBIC)
        arrs.append(np.asarray(rgb, dtype=np.float32) * rescale)
    arr = (np.stack(arrs) - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


def encode_images(images, want_patches=False, batch=16, progress=""):
    """L2-normalized pooled embeddings and optional patch tokens.

    One forward pass per batch; ``pooled`` is the encoder's pooled image
    output (the same vector ``_encode_image_features`` returns), ``patches``
    is the last hidden state of the vision tower ``[N, 196, 768]``.
    """
    import torch

    st = load_encoder()
    model, preproc = st["model"], st["preproc"]
    pooled, patches = [], []
    t0 = time.time()
    for start in range(0, len(images), batch):
        chunk = images[start:start + batch]
        px = _pixel_batch(chunk, preproc)
        with torch.no_grad():
            out = model.vision_model(pixel_values=px)
        p = out.pooler_output
        p = p / p.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pooled.append(p.detach().cpu().numpy().astype(np.float32))
        if want_patches:
            h = out.last_hidden_state
            h = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            patches.append(h.detach().cpu().numpy().astype(np.float16))
        done = min(start + batch, len(images))
        el = time.time() - t0
        print(f"  {progress}{done}/{len(images)} images {el:.0f}s "
              f"({el / max(1, done):.2f}s/img)", flush=True)
    res = {"pooled": np.concatenate(pooled, 0)}
    if want_patches:
        res["patches"] = np.concatenate(patches, 0)
    return res


def encode_texts(texts, batch=32):
    """L2-normalized SigLIP2 text embeddings for a list of prompts."""
    import torch

    st = load_encoder()
    model, preproc = st["model"], st["preproc"]
    from organ.visual_organ import _load_local_clip

    _b, _m, tokenizer, device, _p = _load_local_clip()
    out = []
    for start in range(0, len(texts), batch):
        chunk = [str(t) for t in texts[start:start + batch]]
        kw = {"padding": preproc["padding"], "max_length": int(preproc["max_length"]),
              "truncation": True, "return_tensors": "pt"}
        inp = tokenizer(chunk, **kw)
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            feats = model.get_text_features(**inp)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        out.append(feats.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, 0)


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
def _image_bytes(row):
    img = row.get("image")
    if isinstance(img, dict):
        return img.get("bytes")
    return img


def _stratified(labels, total, per_class=None):
    """Indices spread over classes instead of the file's class-ordered head."""
    labels = np.asarray(labels)
    classes = sorted(set(int(v) for v in labels))
    if per_class is None:
        per_class = max(1, total // max(1, len(classes)))
    picked = []
    for c in classes:
        idx = np.flatnonzero(labels == c)[:per_class]
        picked.extend(int(i) for i in idx)
    return np.asarray(sorted(picked)[:total], dtype=np.int64)


def _spread(n_total, n_want):
    """Every k-th row: keeps document order but covers all of it."""
    if n_want >= n_total:
        return np.arange(n_total)
    step = n_total / float(n_want)
    return np.asarray([int(i * step) for i in range(n_want)], dtype=np.int64)


def cifar100():
    tf = tarfile.open(DATA / "cifar-100-python.tar.gz")
    meta = pickle.load(tf.extractfile("cifar-100-python/meta"), encoding="latin1")
    names = list(meta["fine_label_names"])
    out = {}
    for split in ("train", "test"):
        raw = pickle.load(tf.extractfile(f"cifar-100-python/{split}"), encoding="latin1")
        n = LIMITS["cifar100"][split]
        labels = np.asarray(raw["fine_labels"])
        idx = _stratified(labels, n)
        arr = raw["data"][idx].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        out[split] = {"images": [np.ascontiguousarray(a) for a in arr],
                      "labels": labels[idx].astype(np.uint32),
                      "label_names": names}
    return out


def imagenette():
    root = DATA / "imagenette" / "imagenette2-320"
    wnids = list(IMAGENETTE_NAMES)
    names = [IMAGENETTE_NAMES[w] for w in wnids]
    out = {}
    for split in ("train", "val"):
        n = LIMITS["imagenette"][split]
        per_class = max(1, n // len(wnids))
        files = []
        for w in wnids:
            files.extend(sorted((root / split / w).glob("*.JPEG"))[:per_class])
        labels, images = [], []
        for p in files:
            images.append(np.asarray(_open_image(p)))
            labels.append(wnids.index(p.parent.name))
        out[split] = {"images": images, "labels": np.asarray(labels, dtype=np.uint32),
                      "label_names": names}
    return out


def _open_image(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB").copy()


def _parquet_rows(path_glob):
    import glob
    import pyarrow.parquet as pq

    rows = []
    for p in sorted(glob.glob(str(path_glob))):
        rows.extend(pq.read_table(p).to_pylist())
    return rows


def pope():
    rows = _parquet_rows(DATA / "pope" / "data" / "*.parquet")
    # The shards are grouped by category; interleave so the eval slice has
    # adversarial, popular and random items instead of one category.
    by_cat = {}
    for r in rows:
        by_cat.setdefault(str(r.get("category") or "all"), []).append(r)
    rows = []
    buckets = [by_cat[k] for k in sorted(by_cat)]
    while len(rows) < LIMITS["pope"]["n"] and any(buckets):
        for b in buckets:
            if b and len(rows) < LIMITS["pope"]["n"]:
                rows.append(b.pop(0))
    images, questions, answers = [], [], []
    for r in rows:
        data = _image_bytes(r)
        if not data:
            continue
        images.append(np.asarray(_open_image(io.BytesIO(data))))
        questions.append(r["question"])
        answers.append(1 if str(r["answer"]).lower() == "yes" else 0)
    return {"images": images, "questions": questions,
            "labels": np.asarray(answers, dtype=np.uint32)}


def vqav2(split):
    pat = "vqav2_train/data/*.parquet" if split == "train" else "vqav2_sample/data/*.parquet"
    rows = _parquet_rows(DATA / pat)
    rows = [rows[int(i)] for i in _spread(len(rows), LIMITS["vqav2"][split])]
    images, questions, answers, gold = [], [], [], []
    for r in rows:
        data = _image_bytes(r)
        if not data:
            continue
        images.append(np.asarray(_open_image(io.BytesIO(data))))
        questions.append(r["question"])
        ans = r["answers"]
        if isinstance(ans, str):
            ans = json.loads(ans.replace("'", '"')) if ans.startswith("[") else [ans]
        if isinstance(ans, dict):
            ans = ans.get("answer") or []
        answers.append([str(a) for a in (ans or [])])
        gold.append(str(r.get("multiple_choice_answer") or ""))
    return {"images": images, "questions": questions, "answers": answers, "gold": gold}


def mmbench():
    rows = _parquet_rows(DATA / "mmbench" / "data" / "dev-*.parquet")
    rows = [rows[int(i)] for i in _spread(len(rows), LIMITS["mmbench"]["n"])]
    images, questions, options, answers = [], [], [], []
    for r in rows:
        data = _image_bytes(r)
        if not data:
            continue
        opts = [str(r[k]) for k in ("A", "B", "C", "D")
                if str(r.get(k, "nan")).lower() not in ("nan", "none", "")]
        if len(opts) < 2:
            continue
        images.append(np.asarray(_open_image(io.BytesIO(data))))
        questions.append(str(r["question"]))
        options.append(opts)
        answers.append(str(r.get("answer") or "").strip().upper())
        if len(images) >= LIMITS["mmbench"]["n"]:
            break
    return {"images": images, "questions": questions, "options": options,
            "answers": answers}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def _save(name, payload):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.npz"
    np.savez_compressed(path, **payload)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def extract_cifar():
    ds = cifar100()
    feats = {s: encode_images(ds[s]["images"], progress=f"cifar/{s} ") for s in ds}
    _save("cifar100", {
        "train_x": feats["train"]["pooled"], "train_y": ds["train"]["labels"],
        "test_x": feats["test"]["pooled"], "test_y": ds["test"]["labels"],
        "label_names": np.asarray(ds["train"]["label_names"]),
    })


def extract_imagenette():
    ds = imagenette()
    feats = {s: encode_images(ds[s]["images"], progress=f"imagenette/{s} ") for s in ds}
    _save("imagenette", {
        "train_x": feats["train"]["pooled"], "train_y": ds["train"]["labels"],
        "val_x": feats["val"]["pooled"], "val_y": ds["val"]["labels"],
        "label_names": np.asarray(ds["train"]["label_names"]),
    })


def extract_pope():
    ds = pope()
    feats = encode_images(ds["images"], progress="pope ")
    _save("pope", {"x": feats["pooled"], "y": ds["labels"],
                   "questions": np.asarray(ds["questions"])})


def extract_vqav2():
    out = {}
    for split in ("train", "val"):
        ds = vqav2(split)
        feats = encode_images(ds["images"], want_patches=True, progress=f"vqav2/{split} ")
        ocr_lines = []
        from organ.visual_organ import extract_ocr, load_image_input

        for i, im in enumerate(ds["images"]):
            try:
                from PIL import Image

                buf = io.BytesIO()
                Image.fromarray(im).save(buf, format="PNG")
                ocr = extract_ocr(load_image_input(buf.getvalue()))
                ocr_lines.append([ln.text for ln in ocr.lines][:12])
            except Exception:
                ocr_lines.append([])
            if (i + 1) % 100 == 0:
                print(f"  vqav2/{split} ocr {i + 1}/{len(ds['images'])}", flush=True)
        out.update({
            f"{split}_x": feats["pooled"], f"{split}_patches": feats["patches"],
            f"{split}_q": np.asarray(ds["questions"]),
            f"{split}_answers": np.asarray([json.dumps(a) for a in ds["answers"]]),
            f"{split}_gold": np.asarray(ds["gold"]),
            f"{split}_ocr": np.asarray([json.dumps(a) for a in ocr_lines]),
        })
    _save("vqav2", out)


def extract_mmbench():
    ds = mmbench()
    feats = encode_images(ds["images"], progress="mmbench ")
    _save("mmbench", {"x": feats["pooled"],
                      "questions": np.asarray(ds["questions"]),
                      "options": np.asarray([json.dumps(o) for o in ds["options"]]),
                      "answers": np.asarray(ds["answers"])})


EXTRACTORS = {
    "cifar100": extract_cifar,
    "imagenette": extract_imagenette,
    "pope": extract_pope,
    "vqav2": extract_vqav2,
    "mmbench": extract_mmbench,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(EXTRACTORS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for name in args.datasets:
        path = CACHE / f"{name}.npz"
        if path.is_file() and not args.force:
            print(f"skip {name}: {path} exists", flush=True)
            continue
        print(f"extracting {name}", flush=True)
        t0 = time.time()
        EXTRACTORS[name]()
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
