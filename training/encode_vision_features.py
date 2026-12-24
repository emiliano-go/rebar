#!/usr/bin/env python3
"""Encode a labelled image directory into frozen SigLIP2 feature matrices.

This is the public-data preparation half of ``train_vision_heads.py``:
images are organised as ``<root>/<label>/<image>`` (any public image corpus),
the frozen vision tower is run once, and the pooled L2-normalized embeddings
are written as an ``.npz`` with a deterministic stratified train/test split.

The encoder is never trained. Nothing here reads benchmark answer text.
"""
from __future__ import annotations

import argparse
import io
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _read_image(path: Path):
    from PIL import Image

    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba)
        return im.convert("RGB").copy()


def _pixel_batch(images, preproc):
    import torch

    w, h = int(preproc["width"]), int(preproc["height"])
    mean = np.asarray(preproc["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(preproc["std"], dtype=np.float32).reshape(1, 1, 3)
    rescale = float(preproc["rescale"])
    from PIL import Image

    arrs = []
    for im in images:
        rgb = im.resize((w, h), resample=Image.BICUBIC)
        arrs.append(np.asarray(rgb, dtype=np.float32) * rescale)
    arr = (np.stack(arrs) - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


def encode_images(images: Sequence[object], batch: int = 16,
                  progress: str = "") -> np.ndarray:
    """L2-normalized pooled SigLIP2 embedding per PIL image."""
    import torch
    from organ.visual_encoding import _load_local_clip, _extract_pooler

    backend, model, _tok, device, preproc = _load_local_clip()
    if backend is None or model is None or preproc is None:
        raise SystemExit(
            "no local vision encoder; set REBAR_VISION_MODEL to a local "
            "CLIP/SigLIP/SigLIP2 directory")
    out = []
    for start in range(0, len(images), batch):
        chunk = images[start:start + batch]
        px = _pixel_batch(chunk, preproc).to(device)
        with torch.no_grad():
            out.append(model.vision_model(pixel_values=px).pooler_output)
        done = min(start + batch, len(images))
        print(f"  {progress}{done}/{len(images)}", flush=True)
    pooled = torch.cat(out, 0)
    pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return pooled.detach().cpu().numpy().astype(np.float32)


def collect(root: Path) -> Tuple[Dict[str, List[Path]], List[str]]:
    """Class subdirectories hold images; the directory name is the label."""
    by_label: Dict[str, List[Path]] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        files = [p for p in sorted(child.rglob("*"))
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if files:
            by_label[child.name] = files
    if not by_label:
        raise SystemExit(f"{root}: no <label>/<image> directories found")
    return by_label, sorted(by_label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--max-per-class", type=int, default=0,
                    help="0 keeps every image")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    by_label, labels = collect(Path(args.root))
    rng = random.Random(args.seed)
    train, train_y, test, test_y = [], [], [], []
    for idx, label in enumerate(labels):
        files = list(by_label[label])
        rng.shuffle(files)
        if args.max_per_class:
            files = files[:args.max_per_class]
        n_test = max(1, int(round(len(files) * args.val_fraction)))
        test_files, train_files = files[:n_test], files[n_test:]
        for split_files, xs, ys in ((train_files, train, train_y),
                                    (test_files, test, test_y)):
            imgs = [_read_image(p) for p in split_files]
            feats = encode_images(imgs, batch=args.batch,
                                  progress=f"{label} ") if imgs else \
                np.zeros((0, 1), dtype=np.float32)
            xs.append(feats)
            ys.extend([idx] * len(imgs))
    x_tr = np.concatenate(train, 0)
    x_te = np.concatenate(test, 0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, train_x=x_tr, train_y=np.asarray(train_y, dtype=np.uint32),
                        test_x=x_te, test_y=np.asarray(test_y, dtype=np.uint32),
                        label_names=np.asarray(labels))
    print(f"wrote {out}: train {x_tr.shape} test {x_te.shape} labels {labels}")


if __name__ == "__main__":
    main()
