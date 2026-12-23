#!/usr/bin/env python3
"""Rust/Python vision parity: the SigLIP2 CQ tower against the torch tower.

The production serving path runs the vision tower in Rust (`vision_cq_runtime`
over `librebar_decoder.so`); the research path runs it in torch. This script
feeds the same normalized pixels to both, reports the cosine of their
embeddings, and checks that the difference does not change the zero-shot
answer on CIFAR-100 images.

Usage: run with the main venv and the built Rust artifacts available.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import sys
import tarfile

import numpy as np
from PIL import Image

sys.path.insert(0, "/data/agent-work/wt-vision-bench")
sys.path.insert(0, "/data/agent-work/wt-vision-bench/bench/multibench")

from common import configure_env, write_json  # noqa: E402

DATA = "/data/agent-work/tmp/multibench-data"


def _cifar100(limit):
    tf = tarfile.open(os.path.join(DATA, "cifar-100-python.tar.gz"))
    meta = pickle.load(tf.extractfile("cifar-100-python/meta"), encoding="latin1")
    test = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="latin1")
    names = meta["fine_label_names"]
    for arr, lab in zip(test["data"][:limit], test["fine_labels"][:limit]):
        rgb = arr.reshape(3, 32, 32).transpose(1, 2, 0)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        yield buf.getvalue(), names[lab]


def main():
    configure_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/vision_parity.json")
    args = ap.parse_args()

    from organ.vision_cq_runtime import encode_pixels, vision_cq_status
    from organ.visual_encoding import _image_to_pixel_values, _load_local_clip
    from organ.visual_image import load_image_input

    status = vision_cq_status()
    if not status["ready"]:
        print(json.dumps({"skipped": "Rust vision CQ not available", "status": status}))
        return

    backend, model, tokenizer, device, preproc = _load_local_clip()
    if model is None:
        raise SystemExit("no local vision model; set REBAR_VISION_MODEL")

    rows = list(_cifar100(args.n))
    cosines, py_vecs, rs_vecs = [], [], []
    for data, _label in rows:
        payload = load_image_input(data)
        from organ.visual_organ import _encode_image_features
        _backend, _feats, py = _encode_image_features(payload)
        px = _image_to_pixel_values(payload, preproc, device)
        rs = encode_pixels(px.detach().cpu().numpy())
        if rs is None:
            continue
        a = np.asarray(py, dtype=np.float32)
        b = np.asarray(rs, dtype=np.float32)
        cosines.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        py_vecs.append(a)
        rs_vecs.append(b)
    if not cosines:
        print(json.dumps({"skipped": "no Rust embeddings produced"}))
        return

    # Zero-shot agreement: the same text prompts scored by each image tower.
    from organ.visual_organ import _encode_text_prompts
    class_names = sorted({label for _d, label in rows})
    text = _encode_text_prompts([f"a photo of a {c}" for c in class_names]).cpu().numpy()
    gold = [label for _d, label in rows][:len(py_vecs)]
    out = {
        "dataset": "CIFAR-100 test images",
        "n": len(cosines),
        "cosine_mean": round(float(np.mean(cosines)), 4),
        "cosine_min": round(float(np.min(cosines)), 4),
        "cosine_p10": round(float(np.percentile(cosines, 10)), 4),
        "python_top1": round(float(np.mean([class_names[int((np.asarray(v) @ text.T).argmax())] == g
                                            for v, g in zip(py_vecs, gold)])), 4),
        "rust_top1": round(float(np.mean([class_names[int((np.asarray(v) @ text.T).argmax())] == g
                                          for v, g in zip(rs_vecs, gold)])), 4),
        "answer_agreement": round(float(np.mean([
            int((np.asarray(a) @ text.T).argmax() == (np.asarray(b) @ text.T).argmax())
            for a, b in zip(py_vecs, rs_vecs)])), 4),
        "rust_status": status,
    }
    write_json(args.out, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
