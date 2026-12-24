#!/usr/bin/env python3
"""Visual benchmarks through the production multimodal turn path.

Every item goes through `handle_visual_chat_turn(..., ctl=ToolCtl(...))`, the
same entry the HTTP `/v1/chat/completions` image path uses. CIFAR-100 has no
chat label surface, so it uses the production `/v1/rebar/vision` handler with
an explicit label list and is labelled separately as a per-label ablation.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import tarfile
import tempfile
import time

import pyarrow.parquet as pq
from PIL import Image

from common import configure_env, latency_summary, norm, rss_mb

from run_vision import (_image_bytes, anls, chartqa_relaxed, ocr_norm,
                        _write_temp_image)

DATA = "/data/agent-work/tmp/multibench-data"


def _ctl():
    from rebartools.tool_ctl import ToolCtl

    root = tempfile.mkdtemp(prefix="vision_fullmodel_")
    return ToolCtl(user="vision-fullmodel", data=root)


def _turn(path, question, ctl):
    from organ.visual_organ import handle_visual_chat_turn

    t0 = time.perf_counter()
    turn = handle_visual_chat_turn([path], question, ctl=ctl)
    ms = (time.perf_counter() - t0) * 1000.0
    res = ((turn.get("vision") or {}).get("results") or [{}])[0]
    return turn, res, ms


def run_docvqa(limit, ctl):
    rows = pq.read_table(os.path.join(DATA, "docvqa_val0.parquet")).slice(
        0, limit).to_pylist()
    out, lat = [], []
    for item in rows:
        td, path = _write_temp_image(_image_bytes(item), "vfmdoc_")
        turn, res, ms = _turn(path, item["question"], ctl)
        pred = res.get("answer") or turn.get("reply") or ""
        abstained = bool(res.get("abstained", turn.get("status") == "abstain"))
        golds = item.get("answers") or item.get("answer") or []
        if isinstance(golds, str):
            golds = [golds]
        out.append({"id": item.get("id"), "question": item["question"],
                    "gold": golds, "pred": pred[:1000],
                    "abstained": abstained, "reason": res.get("reason"),
                    "anls": anls(pred, golds), "ms": round(ms, 2)})
        lat.append(ms)
        try:
            os.unlink(path); os.rmdir(td)
        except OSError:
            pass
    n = max(1, len(out))
    return {"n": len(out), "anls": round(sum(r["anls"] for r in out) / n, 4),
            "abstain_rate": round(sum(r["abstained"] for r in out) / n, 4),
            "latency_ms": latency_summary(lat), "items": out}


def run_chartqa(limit, ctl):
    rows = pq.read_table(os.path.join(DATA, "chartqa_val.parquet")).slice(
        0, limit).to_pylist()
    out, lat = [], []
    for item in rows:
        td, path = _write_temp_image(_image_bytes(item), "vfmchart_")
        turn, res, ms = _turn(path, item["query"], ctl)
        pred = res.get("answer") or turn.get("reply") or ""
        abstained = bool(res.get("abstained", turn.get("status") == "abstain"))
        golds = item.get("label") or []
        if isinstance(golds, str):
            golds = [golds]
        human = int(item.get("human_or_machine") or 0) == 1
        official = chartqa_relaxed(pred, golds, human) if not abstained else 0.0
        pn = norm(pred)
        relaxed = 0 if abstained else int(any(
            norm(g) and (norm(g) in pn or pn in norm(g) or
                         norm(g).replace(",", "") in pn.replace(",", ""))
            for g in golds))
        out.append({"question": item["query"], "gold": golds,
                    "pred": pred[:1000], "human": human,
                    "abstained": abstained, "reason": res.get("reason"),
                    "exact": int(any(pn == norm(g) for g in golds)),
                    "relaxed": relaxed, "official": official,
                    "ms": round(ms, 2)})
        lat.append(ms)
        try:
            os.unlink(path); os.rmdir(td)
        except OSError:
            pass
    n = max(1, len(out))
    answered = sum(1 for r in out if not r["abstained"])
    return {"n": len(out),
            "exact_match": round(sum(r["exact"] for r in out) / n, 4),
            "relaxed_accuracy": round(sum(r["relaxed"] for r in out) / n, 4),
            "official_relaxed": round(sum(r["official"] for r in out) / n, 4),
            "answered": answered,
            "abstain_rate": round(sum(r["abstained"] for r in out) / n, 4),
            "latency_ms": latency_summary(lat), "items": out}


def run_ocrbench_slice(datasets, limit, ctl):
    path = os.path.join(DATA, "ocrbench/data/test-00000-of-00001.parquet")
    all_rows = pq.read_table(path).to_pylist()
    rows = []
    for ds in datasets:
        rows.extend([r for r in all_rows if r["dataset"] == ds][:limit])
    out, lat = [], []
    for item in rows:
        td, p = _write_temp_image(_image_bytes(item), "vfmocr_")
        turn, res, ms = _turn(p, item["question"], ctl)
        pred = res.get("answer") or turn.get("reply") or ""
        ocr_text = ((res.get("ocr") or {}).get("text") or "")
        gold = item["answer"] if isinstance(item["answer"], list) else [item["answer"]]
        out.append({"dataset": item["dataset"],
                    "type": item.get("question_type"),
                    "question": item["question"], "gold": gold,
                    "pred": pred[:500], "ocr_text": ocr_text[:2000],
                    "exact": int(any(ocr_norm(pred) == ocr_norm(g) for g in gold)),
                    "line_recall": int(any(ocr_norm(g) and ocr_norm(g) in
                                           ocr_norm(ocr_text) for g in gold)),
                    "abstained": bool(res.get("abstained",
                                              turn.get("status") == "abstain")),
                    "reason": res.get("reason"), "ms": round(ms, 2)})
        lat.append(ms)
        try:
            os.unlink(p); os.rmdir(td)
        except OSError:
            pass
    n = max(1, len(out))
    by = {}
    for r in out:
        d = by.setdefault(r["dataset"], {"n": 0, "exact": 0, "recall": 0})
        d["n"] += 1; d["exact"] += r["exact"]; d["recall"] += r["line_recall"]
    for d in by.values():
        d["exact"] = round(d["exact"] / d["n"], 4)
        d["recall"] = round(d["recall"] / d["n"], 4)
    return {"n": len(out), "datasets": list(datasets),
            "accuracy": round(sum(r["exact"] for r in out) / n, 4),
            "line_recall": round(sum(r["line_recall"] for r in out) / n, 4),
            "abstain_rate": round(sum(r["abstained"] for r in out) / n, 4),
            "latency_ms": latency_summary(lat), "by_dataset": by, "items": out}


def run_cifar100(limit, ctl):
    """Production `/v1/rebar/vision` endpoint with explicit CIFAR labels.

    This is a per-label component benchmark: the chat turn has no label-list
    input, so it cannot score CIFAR-100 classes directly.
    """
    from tool_system.api_cq import run_cq_vision

    tf = tarfile.open(os.path.join(DATA, "cifar-100-python.tar.gz"))
    meta = pickle.load(tf.extractfile("cifar-100-python/meta"), encoding="latin1")
    test = pickle.load(tf.extractfile("cifar-100-python/test"), encoding="latin1")
    names = meta["fine_label_names"]
    out, lat = [], []
    n = min(limit, len(test["data"]))
    for i in range(n):
        arr = test["data"][i].reshape(3, 32, 32).transpose(1, 2, 0)
        td = tempfile.mkdtemp(prefix="vfmncifar_")
        path = os.path.join(td, "x.png")
        Image.fromarray(arr).save(path)
        t0 = time.perf_counter()
        status, res = run_cq_vision({"path": path, "labels": names}, None, ctl=ctl)
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            os.unlink(path); os.rmdir(td)
        except OSError:
            pass
        gold = names[int(test["fine_labels"][i])]
        pred = ((res.get("classification") or {}).get("top_label") or "")
        out.append({"gold": gold, "pred": pred,
                    "correct": pred == gold, "http": status,
                    "confidence": (res.get("classification") or {}).get("confidence"),
                    "ms": round(ms, 2)})
        lat.append(ms)
    n = max(1, len(out))
    return {"n": len(out), "top1": round(sum(r["correct"] for r in out) / n, 4),
            "latency_ms": latency_summary(lat), "items": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docvqa-limit", type=int, default=100)
    ap.add_argument("--chartqa-limit", type=int, default=100)
    ap.add_argument("--ocrbench-datasets", default="IAM,SROIE")
    ap.add_argument("--ocrbench-limit", type=int, default=50)
    ap.add_argument("--cifar-limit", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    configure_env()
    ctl = _ctl()
    out = {"protocol": "production multimodal turn: handle_visual_chat_turn(images, text, ctl=ToolCtl)",
           "path": os.getcwd(), "seconds": 0.0}
    t0 = time.perf_counter()
    if args.docvqa_limit:
        step = time.perf_counter()
        out["docvqa"] = run_docvqa(args.docvqa_limit, ctl)
        out["docvqa"]["seconds"] = round(time.perf_counter() - step, 1)
    if args.chartqa_limit:
        step = time.perf_counter()
        out["chartqa"] = run_chartqa(args.chartqa_limit, ctl)
        out["chartqa"]["seconds"] = round(time.perf_counter() - step, 1)
    if args.ocrbench_limit:
        step = time.perf_counter()
        out["ocrbench_slice"] = run_ocrbench_slice(
            [x for x in args.ocrbench_datasets.split(",") if x],
            args.ocrbench_limit, ctl)
        out["ocrbench_slice"]["seconds"] = round(time.perf_counter() - step, 1)
    if args.cifar_limit:
        step = time.perf_counter()
        out["cifar100_vision_endpoint"] = run_cifar100(args.cifar_limit, ctl)
        out["cifar100_vision_endpoint"]["seconds"] = round(
            time.perf_counter() - step, 1)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                          if kk in ("n", "anls", "exact_match", "relaxed_accuracy",
                                    "official_relaxed", "top1", "accuracy",
                                    "line_recall", "abstain_rate", "by_dataset",
                                    "seconds")}
                      for k, v in out.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
