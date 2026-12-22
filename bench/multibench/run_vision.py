#!/usr/bin/env python3
"""Pillar 8: document/chart OCR QA and CIFAR-100 zero-shot."""
from __future__ import annotations

import argparse
import io
import os
import pickle
import tarfile
import tempfile
import time

import pyarrow.parquet as pq
from PIL import Image

from common import (configure_env, latency_summary, norm, rss_mb, write_json)

DATA = "/data/agent-work/tmp/multibench-data"


def edit_distance(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds):
    p = norm(pred)
    best = 0.0
    for g in golds:
        gn = norm(g)
        d = edit_distance(p, gn)
        score = 1.0 - d / max(1, len(p), len(gn))
        if score < 0.5:
            score = 0.0
        best = max(best, score)
    return best


def _image_bytes(row):
    img = row.get("image")
    if isinstance(img, dict):
        return img.get("bytes")
    return img


def run_docvqa(limit):
    configure_env()
    from organ.visual_organ import analyze_image
    table = pq.read_table(os.path.join(DATA, "docvqa_val0.parquet")).slice(0, limit)
    rows = table.to_pylist()
    out, lat = [], []
    for item in rows:
        data = _image_bytes(item)
        td = tempfile.mkdtemp(prefix="mbdoc_")
        path = os.path.join(td, "page.png")
        with open(path, "wb") as fh:
            fh.write(data)
        t0 = time.perf_counter()
        res = analyze_image(path, question=item["question"])
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            os.unlink(path)
            os.rmdir(td)
        except OSError:
            pass
        pred = res.get("answer") or ""
        golds = item.get("answers") or []
        if isinstance(golds, str):
            golds = [golds]
        score = anls(pred, golds) if not res.get("abstained") else 0.0
        out.append({
            "id": str(item.get("questionId")), "question": item["question"],
            "gold": golds, "pred": pred[:1000],
            "abstained": bool(res.get("abstained")), "reason": res.get("reason"),
            "anls": round(score, 4), "ms": round(ms, 2),
        })
        lat.append(ms)
    n = max(1, len(out))
    return {
        "dataset": "lmms-lab/DocVQA (DocVQA validation, shard 0)",
        "n": len(out),
        "anls": round(sum(r["anls"] for r in out) / n, 4),
        "answered": sum(1 for r in out if not r["abstained"]),
        "abstain_rate": round(sum(1 for r in out if r["abstained"]) / n, 4),
        "latency_ms": latency_summary(lat),
        "peak_rss_mb": rss_mb(),
        "examples": out[:10],
    }


def run_chartqa(limit):
    configure_env()
    from organ.visual_organ import analyze_image
    table = pq.read_table(os.path.join(DATA, "chartqa_val.parquet")).slice(0, limit)
    rows = table.to_pylist()
    out, lat = [], []
    for item in rows:
        data = _image_bytes(item)
        td = tempfile.mkdtemp(prefix="mbchart_")
        path = os.path.join(td, "chart.png")
        with open(path, "wb") as fh:
            fh.write(data)
        t0 = time.perf_counter()
        res = analyze_image(path, question=item["query"])
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            os.unlink(path)
            os.rmdir(td)
        except OSError:
            pass
        pred = res.get("answer") or ""
        golds = item.get("label") or []
        if isinstance(golds, str):
            golds = [golds]
        pn = norm(pred)
        abstained = bool(res.get("abstained"))
        exact = int(any(pn == norm(g) for g in golds))
        # An abstention is not an answer: its refusal text repeats the
        # question, so a gold substring found there would score the turn as
        # right for declining. Only an answered turn can be relaxed-correct.
        relaxed = 0 if abstained else int(any(
            norm(g) and (norm(g) in pn or pn in norm(g) or
                         norm(g).replace(",", "") in pn.replace(",", ""))
            for g in golds))
        out.append({
            "question": item["query"], "gold": golds, "pred": pred[:1000],
            "abstained": abstained, "reason": res.get("reason"),
            "exact": exact, "relaxed": relaxed, "ms": round(ms, 2),
        })
        lat.append(ms)
    n = max(1, len(out))
    answered = sum(1 for r in out if not r["abstained"])
    return {
        "dataset": "HuggingFaceM4/ChartQA validation",
        "n": len(out),
        "exact_match": round(sum(r["exact"] for r in out) / n, 4),
        "relaxed_accuracy": round(sum(r["relaxed"] for r in out) / n, 4),
        "relaxed_answered": round(
            sum(r["relaxed"] for r in out) / max(1, answered), 4),
        "answered": answered,
        "abstain_rate": round(sum(1 for r in out if r["abstained"]) / n, 4),
        "latency_ms": latency_summary(lat),
        "peak_rss_mb": rss_mb(),
        "examples": out[:10],
    }


def run_cifar100(limit):
    configure_env()
    from organ.visual_organ import (OcrResult, classify_image,
                                    load_image_input)
    tf = tarfile.open(os.path.join(DATA, "cifar-100-python.tar.gz"))
    meta = pickle.load(tf.extractfile("cifar-100-python/meta"), encoding="latin1")
    test = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="latin1")
    names = meta["fine_label_names"]
    empty = OcrResult(False, None, "eng", "")
    out, lat = [], []
    n = min(limit, len(test["data"]))
    for i in range(n):
        arr = test["data"][i].reshape(3, 32, 32).transpose(1, 2, 0)
        td = tempfile.mkdtemp(prefix="mbcifar_")
        path = os.path.join(td, "x.png")
        Image.fromarray(arr).save(path)
        t0 = time.perf_counter()
        res = classify_image(load_image_input(path), empty, labels=names)
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            os.unlink(path)
            os.rmdir(td)
        except OSError:
            pass
        gold = names[int(test["fine_labels"][i])]
        out.append({"gold": gold, "pred": res.top_label,
                    "correct": res.top_label == gold,
                    "confidence": round(float(res.confidence), 4),
                    "ms": round(ms, 2)})
        lat.append(ms)
    n = max(1, len(out))
    return {
        "dataset": "CIFAR-100 test (first %d)" % len(out),
        "n": len(out),
        "top1": round(sum(r["correct"] for r in out) / n, 4),
        "chance": 0.01,
        "latency_ms": latency_summary(lat),
        "peak_rss_mb": rss_mb(),
        "examples": out[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/vision.json")
    ap.add_argument("--docvqa-limit", type=int, default=500)
    ap.add_argument("--chartqa-limit", type=int, default=500)
    ap.add_argument("--cifar-limit", type=int, default=1000)
    args = ap.parse_args()
    t0 = time.time()
    result = {
        "pillar": "8. Vision & Document OCR",
        "docvqa": run_docvqa(args.docvqa_limit),
        "chartqa": run_chartqa(args.chartqa_limit),
        "cifar100_zero_shot": run_cifar100(args.cifar_limit),
        "not_run": {
            "imagenet_zero_shot": "ImageNet-1k validation is not present locally and the public HuggingFace copy is gated; CIFAR-100 is the zero-shot control."
        },
        "seconds": round(time.time() - t0, 1),
    }
    write_json(args.out, result)
    print("VISION-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
