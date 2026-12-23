#!/usr/bin/env python3
"""General visual benchmarks: CIFAR-10/100, ImageNette, POPE, MME, MMBench.

The OCR pillar asks whether the organ can read a page; this one asks whether
it can see an image. Every task runs through the same frozen SigLIP2 encoder
(plus the prompt ensemble), with an optional linear/MLP probe to separate
"the embedding already knows this" from "the zero-shot wording is weak".

Zero-shot is the headline number; a probe is always reported beside it and
labelled as supervised. No local LLM, no benchmark-specific answer rules.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import pickle
import random
import re
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from common import configure_env, latency_summary, norm, write_json

DATA = "/data/agent-work/tmp/multibench-data"
CIFAR10_DIR = "/data/agent-work/tmp/cifar/cifar-10-batches-py"

_IMAGE_NETTE = {
    "n01440764": "tench", "n02102040": "English springer",
    "n02979186": "cassette player", "n03000684": "chain saw",
    "n03028079": "church", "n03394916": "French horn",
    "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888257": "parachute",
}


# ---------------------------------------------------------------- embeddings
def _payload_from_array(arr: np.ndarray):
    from organ.visual_organ import load_image_input

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return load_image_input(buf.getvalue())


def _payload_from_bytes(data: bytes):
    from organ.visual_organ import load_image_input

    return load_image_input(data)


def _embed_payload(payload) -> np.ndarray:
    from organ.visual_organ import _encode_image_features

    backend, _feats, vec = _encode_image_features(payload)
    if backend is None or vec is None:
        raise RuntimeError("vision encoder unavailable")
    return np.asarray(vec, dtype=np.float32)


def _embed_texts(texts: Sequence[str]) -> np.ndarray:
    from organ.visual_organ import _encode_text_prompts

    feats = _encode_text_prompts(list(texts))
    if feats is None:
        raise RuntimeError("text encoder unavailable")
    return feats.detach().cpu().numpy().astype(np.float32)


def _empty_ocr():
    from organ.visual_core import OcrResult

    return OcrResult(False, None, "eng", "")


def _zero_shot(payload, labels: Sequence[str]) -> Dict[str, Any]:
    from organ.visual_organ import classify_image

    res = classify_image(payload, _empty_ocr(), labels=list(labels))
    return {"top": res.top_label, "scores": res.scores[:5]}


def _retrieval(image_embs: np.ndarray, text_embs: np.ndarray,
               labels: Sequence[str], k: int = 5) -> Dict[str, float]:
    sims = image_embs @ text_embs.T
    order = np.argsort(-sims, axis=1)
    r1 = sum(1 for i, o in enumerate(order) if labels[o[0]] == labels[i]) / max(1, len(labels))
    rk = sum(1 for i, o in enumerate(order) if labels[i] in [labels[j] for j in o[:k]]) / max(1, len(labels))
    return {"recall@1": round(float(r1), 4), f"recall@{k}": round(float(rk), 4)}


# -------------------------------------------------------------------- CIFAR
def _cifar10():
    meta = pickle.load(open(os.path.join(CIFAR10_DIR, "batches.meta"), "rb"), encoding="latin1")
    names = meta["label_names"]
    train = {"data": [], "labels": []}
    for i in range(1, 6):
        b = pickle.load(open(os.path.join(CIFAR10_DIR, f"data_batch_{i}"), "rb"), encoding="latin1")
        train["data"].extend(b["data"])
        train["labels"].extend(b["labels"])
    test = pickle.load(open(os.path.join(CIFAR10_DIR, "test_batch"), "rb"), encoding="latin1")
    return names, (train["data"], train["labels"]), (test["data"], test["labels"])


def _cifar100():
    tf = tarfile.open(os.path.join(DATA, "cifar-100-python.tar.gz"))
    meta = pickle.load(tf.extractfile("cifar-100-python/meta"), encoding="latin1")
    train = pickle.load(tf.extractfile("cifar-100-python/train"), encoding="latin1")
    test = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="latin1")
    return (meta["fine_label_names"],
            (train["data"], train["fine_labels"]),
            (test["data"], test["fine_labels"]))


def _cifar_payload(arr) -> Any:
    return _payload_from_array(arr.reshape(3, 32, 32).transpose(1, 2, 0))


def run_cifar(name: str, names, train, test, limit: int, probe_limit: int) -> Dict[str, Any]:
    """Zero-shot top-1 on the test split, plus a probe trained on train."""
    from organ.visual_probe import LinearProbe

    t0 = time.time()
    xs, ys = [], []
    for arr, lab in zip(test[0][:limit], test[1][:limit]):
        xs.append(_embed_payload(_cifar_payload(arr)))
        ys.append(names[lab])
    embs = np.vstack(xs)
    text = _embed_texts(names)
    sims = embs @ text.T

    correct = sum(1 for i, row in enumerate(sims) if names[int(row.argmax())] == ys[i])
    retr = _retrieval(embs, text, ys)
    out: Dict[str, Any] = {
        "dataset": f"{name} test (first {len(ys)})",
        "n": len(ys),
        "zero_shot_top1": round(correct / max(1, len(ys)), 4),
        "chance": round(1 / len(names), 4),
        "retrieval": retr,
        "latency_s": round(time.time() - t0, 1),
    }
    if probe_limit:
        tx, ty = [], []
        for arr, lab in zip(train[0][:probe_limit], train[1][:probe_limit]):
            tx.append(_embed_payload(_cifar_payload(arr)))
            ty.append(names[lab])
        probe = LinearProbe(ridge=10.0).fit(tx, ty)
        out["linear_probe_top1"] = round(probe.score(embs, ys), 4)
        out["probe_train_n"] = len(ty)
        out["probe_note"] = "supervised on the dataset train split; not zero-shot"
    return out


# ---------------------------------------------------------------- ImageNette
def run_imagenette(limit: int, probe_limit: int) -> Dict[str, Any]:
    root = os.path.join(DATA, "imagenette", "imagenette2-320")
    val = sorted(glob.glob(os.path.join(root, "val", "*", "*.JPEG")))
    train = sorted(glob.glob(os.path.join(root, "train", "*", "*.JPEG")))
    if not val:
        return {"skipped": "imagenette val not present"}
    from organ.visual_probe import LinearProbe

    t0 = time.time()
    labels = [_IMAGE_NETTE.get(os.path.basename(os.path.dirname(p)), os.path.basename(os.path.dirname(p)))
              for p in val[:limit]]
    embs = np.vstack([_embed_payload(_payload_from_bytes(open(p, "rb").read())) for p in val[:limit]])
    class_names = sorted(set(_IMAGE_NETTE.values()))
    text = _embed_texts(class_names)
    sims = embs @ text.T
    correct = sum(1 for i, row in enumerate(sims) if class_names[int(row.argmax())] == labels[i])
    out: Dict[str, Any] = {
        "dataset": f"ImageNette val (first {len(labels)})",
        "n": len(labels),
        "zero_shot_top1": round(correct / max(1, len(labels)), 4),
        "chance": 0.1,
        "retrieval": _retrieval(embs, text, labels),
        "latency_s": round(time.time() - t0, 1),
    }
    if probe_limit:
        train_sub = train[:probe_limit]
        ty = [_IMAGE_NETTE.get(os.path.basename(os.path.dirname(p)), os.path.basename(os.path.dirname(p)))
              for p in train_sub]
        tx = [_embed_payload(_payload_from_bytes(open(p, "rb").read())) for p in train_sub]
        probe = LinearProbe(ridge=10.0).fit(tx, ty)
        out["linear_probe_top1"] = round(probe.score(embs, labels), 4)
        out["probe_train_n"] = len(ty)
        out["probe_note"] = "supervised on the dataset train split; not zero-shot"
    return out


# --------------------------------------------------------------------- POPE
def _object_from_presence_question(q: str) -> str:
    m = re.search(r"is there (?:an|a|the)?\s*(.+?)\s+in the image", q or "", re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"\b(?:is|are) (?:there )?(?:a|an|the)?\s*(.+?)\s+(?:present|visible)", q or "", re.I)
    return m.group(1).strip() if m else ""


def run_pope(limit: int, threshold: float, reference_text: np.ndarray) -> Dict[str, Any]:
    files = sorted(glob.glob(os.path.join(DATA, "pope", "**", "*.parquet"), recursive=True))
    if not files:
        return {"skipped": "POPE parquet not present"}
    rows = []
    for f in files:
        rows.extend(pq.read_table(f).to_pylist())
    rows = rows[:limit]
    out, lat = [], []
    for item in rows:
        t0 = time.time()
        payload = _payload_from_bytes(item["image"]["bytes"])
        emb = _embed_payload(payload)
        obj = _object_from_presence_question(item["question"])
        if not obj:
            continue
        obj_sim = float(_embed_texts([f"a photo of a {obj}"])[0] @ emb)
        # A raw cosine is not comparable across images; its percentile among
        # a fixed reference vocabulary is. The threshold on that percentile
        # is calibrated on CIFAR-100 presence, not on this benchmark.
        ref = reference_text @ emb
        pct = float((ref < obj_sim).mean())
        pred = "yes" if pct >= threshold else "no"
        out.append({"gold": str(item["answer"]).lower().strip(), "pred": pred,
                    "category": item.get("category"), "question": item["question"],
                    "percentile": round(pct, 4)})
        lat.append((time.time() - t0) * 1000.0)
    n = max(1, len(out))
    tp = sum(1 for r in out if r["gold"] == "yes" and r["pred"] == "yes")
    fp = sum(1 for r in out if r["gold"] != "yes" and r["pred"] == "yes")
    fn = sum(1 for r in out if r["gold"] == "yes" and r["pred"] != "yes")
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    by_cat: Dict[str, List[int]] = {}
    for r in out:
        c = by_cat.setdefault(str(r["category"]), [0, 0])
        c[0] += int(r["pred"] == r["gold"])
        c[1] += 1
    return {
        "dataset": "POPE (COCO val subset, first %d)" % len(out),
        "n": len(out),
        "accuracy": round(sum(1 for r in out if r["pred"] == r["gold"]) / n, 4),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        "yes_ratio": round(sum(1 for r in out if r["pred"] == "yes") / n, 4),
        "per_category": {k: round(v[0] / v[1], 4) for k, v in by_cat.items()},
        "latency_ms": latency_summary(lat),
        "items": out,
    }


# ---------------------------------------------------------------------- MME
def run_mme(limit: int, threshold: float) -> Dict[str, Any]:
    files = sorted(glob.glob(os.path.join(DATA, "mme", "**", "*.parquet"), recursive=True))
    if not files:
        return {"skipped": "MME parquet not present"}
    rows = []
    for f in files:
        rows.extend(pq.read_table(f).to_pylist())
    rows = rows[:limit]
    out, lat = [], []
    for item in rows:
        t0 = time.time()
        payload = _payload_from_bytes(item["image"]["bytes"])
        emb = _embed_payload(payload)
        q = item["question"]
        text = _embed_texts([f"yes. {q}", f"no. {q}"])
        sims = text @ emb
        margin = float(sims[0] - sims[1])
        pred = "yes" if margin >= threshold else "no"
        gold = str(item["answer"]).lower().strip()
        out.append({"gold": gold, "pred": pred, "category": item.get("category"),
                    "question": q, "margin": round(margin, 4)})
        lat.append((time.time() - t0) * 1000.0)
    n = max(1, len(out))
    by_cat: Dict[str, List[int]] = {}
    for r in out:
        c = by_cat.setdefault(str(r["category"]), [0, 0])
        c[0] += int(r["pred"] == r["gold"])
        c[1] += 1
    return {
        "dataset": "MME yes/no (first %d)" % len(out),
        "n": len(out),
        "accuracy": round(sum(1 for r in out if r["pred"] == r["gold"]) / n, 4),
        "per_category": {k: round(v[0] / v[1], 4) for k, v in sorted(by_cat.items())},
        "latency_ms": latency_summary(lat),
        "items": out,
    }


def calibrate_yesno(limit: int = 100) -> float:
    """Margin threshold for a yes/no question, calibrated on CIFAR-100.

    The same "Is there a <class> in the image?" form is asked about images
    that do and do not contain the class, so the threshold that separates
    yes from no margins is learned on a different task than the one it is
    then applied to (POPE, MME). The eval benchmark's labels are not used.
    """
    names, _train, test = _cifar100()
    rng = random.Random(0)
    pairs: List[Tuple[float, bool]] = []
    for arr, lab in zip(test[0][:limit], test[1][:limit]):
        emb = _embed_payload(_cifar_payload(arr))
        others = rng.sample([j for j in range(len(names)) if j != lab], 2)
        for cls, present in [(names[lab], True)] + [(names[j], False) for j in others]:
            q = f"Is there a {cls} in the image?"
            txt = _embed_texts([f"yes. {q}", f"no. {q}"])
            s = txt @ emb
            pairs.append((float(s[0] - s[1]), present))
    if not pairs:
        return 0.0
    cands = sorted({m for m, _p in pairs})
    best = (0.0, 0.0)
    for thr in cands:
        tpr = sum(1 for m, p in pairs if p and m >= thr) / max(1, sum(1 for _m, p in pairs if p))
        tnr = sum(1 for m, p in pairs if not p and m < thr) / max(1, sum(1 for _m, p in pairs if not p))
        bal = 0.5 * (tpr + tnr)
        if bal > best[0]:
            best = (bal, thr)
    return round(float(best[1]), 4)


def calibrate_presence(limit: int = 80) -> Tuple[float, np.ndarray]:
    """Percentile threshold for object presence, calibrated on CIFAR-100.

    For an image, an object prompt's similarity is expressed as its
    percentile among a fixed 100-class vocabulary, which removes the
    per-image scale. A class that is present should sit high in that
    distribution and one that is absent should not; the separating
    percentile is learned on CIFAR and then applied unchanged to POPE.
    """
    names, _train, test = _cifar100()
    ref = _embed_texts(names)
    rng = random.Random(0)
    pairs: List[Tuple[float, bool]] = []
    for arr, lab in zip(test[0][:limit], test[1][:limit]):
        emb = _embed_payload(_cifar_payload(arr))
        sims = ref @ emb
        for j, present in [(lab, True)] + [(j, False) for j in
                                          rng.sample([x for x in range(len(names)) if x != lab], 3)]:
            pct = float((sims < sims[j]).mean())
            pairs.append((pct, present))
    best = (0.0, 0.5)
    for thr in sorted({p for p, _ in pairs}):
        tpr = sum(1 for p, y in pairs if y and p >= thr) / max(1, sum(1 for _p, y in pairs if y))
        tnr = sum(1 for p, y in pairs if not y and p < thr) / max(1, sum(1 for _p, y in pairs if not y))
        bal = 0.5 * (tpr + tnr)
        if bal > best[0]:
            best = (bal, thr)
    return round(float(best[1]), 4), ref


# ------------------------------------------------------------------ MMBench
def run_mmbench(limit: int) -> Dict[str, Any]:
    files = sorted(glob.glob(os.path.join(DATA, "mmbench", "**", "*.parquet"), recursive=True))
    if not files:
        return {"skipped": "MMBench parquet not present"}
    rows = []
    for f in files:
        rows.extend(pq.read_table(f).to_pylist())
    rows = rows[:limit]
    out, lat = [], []
    for item in rows:
        t0 = time.time()
        payload = _payload_from_bytes(item["image"]["bytes"])
        emb = _embed_payload(payload)
        q = item.get("question") or ""
        hint = str(item.get("hint") or "")
        if hint.lower() in ("nan", "none"):
            hint = ""
        opts = []
        for key in ("A", "B", "C", "D"):
            opt = item.get(f"option_{key}") or item.get(key) or item.get(f"options_{key}")
            if opt and str(opt).lower() not in ("nan", "none", ""):
                opts.append((key, str(opt)))
        if not opts:
            hint = str(item.get("hint") or "")
            for m in re.finditer(r"([A-D])\.\s*(.+?)(?=\s*[A-D]\.|$)", hint, re.S):
                opts.append((m.group(1), m.group(2).strip()))
        if not opts:
            continue
        prompt_q = (hint + " " + q).strip()[:400]
        text = _embed_texts([f"{prompt_q} {opt}" for _k, opt in opts])
        sims = text @ emb
        pred = opts[int(sims.argmax())][0]
        gold = str(item.get("answer") or "").strip()
        if gold not in {k for k, _o in opts}:
            continue
        out.append({"gold": gold, "pred": pred, "question": q,
                    "category": item.get("category") or item.get("l2-category")})
        lat.append((time.time() - t0) * 1000.0)
    n = max(1, len(out))
    return {
        "dataset": "MMBench dev (first %d)" % len(out),
        "n": len(out),
        "accuracy": round(sum(1 for r in out if r["pred"] == r["gold"]) / n, 4),
        "chance": 0.25,
        "latency_ms": latency_summary(lat),
        "items": out,
    }


def main():
    configure_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/general_vision.json")
    ap.add_argument("--cifar-limit", type=int, default=1000)
    ap.add_argument("--probe-train-limit", type=int, default=10000)
    ap.add_argument("--imagenette-limit", type=int, default=1000)
    ap.add_argument("--pope-limit", type=int, default=1500)
    ap.add_argument("--mme-limit", type=int, default=600)
    ap.add_argument("--mmbench-limit", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    result: Dict[str, Any] = {"pillar": "general vision", "tasks": {}}
    tasks = result["tasks"]
    names, train, test = _cifar10()
    tasks["cifar10"] = run_cifar("CIFAR-10", names, train, test,
                                args.cifar_limit, args.probe_train_limit)
    print("cifar10 done", round(time.time() - t0, 1), flush=True)
    names, train, test = _cifar100()
    tasks["cifar100"] = run_cifar("CIFAR-100", names, train, test,
                                 args.cifar_limit, args.probe_train_limit)
    print("cifar100 done", round(time.time() - t0, 1), flush=True)
    tasks["imagenette"] = run_imagenette(args.imagenette_limit, args.probe_train_limit)
    print("imagenette done", round(time.time() - t0, 1), flush=True)
    yesno_threshold = calibrate_yesno()
    result["yesno_threshold_cifar_calibration"] = yesno_threshold
    print("yesno threshold", yesno_threshold, flush=True)
    presence_threshold, presence_ref = calibrate_presence()
    result["presence_percentile_cifar_calibration"] = presence_threshold
    print("presence threshold", presence_threshold, flush=True)
    tasks["pope"] = run_pope(args.pope_limit, presence_threshold, presence_ref)
    print("pope done", round(time.time() - t0, 1), flush=True)
    tasks["mme"] = run_mme(args.mme_limit, yesno_threshold)
    print("mme done", round(time.time() - t0, 1), flush=True)
    tasks["mmbench"] = run_mmbench(args.mmbench_limit)
    print("mmbench done", round(time.time() - t0, 1), flush=True)
    result["seconds"] = round(time.time() - t0, 1)
    write_json(args.out, result)
    print("GENERAL-VISION-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
