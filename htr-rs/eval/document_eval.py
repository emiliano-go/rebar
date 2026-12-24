#!/usr/bin/env python3
"""Resumable, sharded HTR before/after runner for OCRBench, DOCVQA and SROIE.

Uses the same organ entry points and metric definitions as
bench/multibench/run_vision.py, with one JSONL record per item so a long
handwritten-scale run can be resumed and split across processes.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "bench/multibench"))
from common import configure_env, norm  # noqa: E402

configure_env()
_mode = os.environ.get("HTR_MODE")
if _mode is None:
    _mode = "on" if os.environ.get("REBAR_OCR_HTR", "").lower() in (
        "1", "true", "on", "yes") else "off"
os.environ["REBAR_OCR_HTR"] = "0" if _mode == "off" else "1"

import pyarrow.parquet as pq  # noqa: E402

DATA = os.environ.get("REBAR_MULTIBENCH_DATA", "/data/agent-work/tmp/multibench-data")


def ocr_norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s%.+-]", "", s)
    return s.strip()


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


def sroie_fields(text):
    return {
        "company": (re.search(r"<s_company>(.*?)</s_company>", text or "", re.S) or [None, ""])[1].strip(),
        "date": (re.search(r"<s_date>(.*?)</s_date>", text or "", re.S) or [None, ""])[1].strip(),
        "address": (re.search(r"<s_address>(.*?)</s_address>", text or "", re.S) or [None, ""])[1].strip(),
        "total": (re.search(r"<s_total>(.*?)</s_total>", text or "", re.S) or [None, ""])[1].strip(),
    }


def write_temp(data, prefix="htreval_"):
    td = tempfile.mkdtemp(prefix=prefix)
    path = os.path.join(td, "page.png")
    with open(path, "wb") as fh:
        fh.write(data)
    return td, path


def load_rows(task):
    if task == "ocrbench":
        path = os.path.join(DATA, "ocrbench/data/test-00000-of-00001.parquet")
        return pq.read_table(path).to_pylist()
    if task == "docvqa":
        path = os.path.join(DATA, "docvqa_val0.parquet")
        return pq.read_table(path).to_pylist()
    if task == "sroie":
        base = os.path.join(DATA, "sroie/data")
        rows = []
        for name in sorted(os.listdir(base)):
            if name.endswith(".parquet"):
                rows.extend(pq.read_table(os.path.join(base, name)).to_pylist())
        return rows
    raise ValueError(task)


def item_key(task, item, index):
    if task == "ocrbench":
        return f"ocrb:{index}"
    if task == "docvqa":
        return f"docvqa:{item.get('questionId')}"
    return f"sroie:{index}"


def run_item(task, item):
    from organ.visual_organ import (analyze_image, _extract_receipt_total,
                                    _answer_from_ocr_units, extract_ocr,
                                    load_image_input)
    from organ.visual_layout import receipt_fields

    img = item.get("image")
    data = img.get("bytes") if isinstance(img, dict) else img
    td, p = write_temp(data)
    t0 = time.perf_counter()
    try:
        if task == "ocrbench":
            res = analyze_image(p, question=item["question"])
            gold = item["answer"] if isinstance(item["answer"], list) else [item["answer"]]
            pred = res.get("answer") or ""
            ocr_text = (res.get("ocr") or {}).get("text") or ""
            row = {
                "dataset": item.get("dataset"), "type": item.get("question_type"),
                "question": item["question"], "gold": gold, "pred": pred[:500],
                "ocr_text": ocr_text[:2000],
                "exact": int(any(ocr_norm(pred) == ocr_norm(g) for g in gold)),
                "line_recall": int(any(ocr_norm(g) and ocr_norm(g) in ocr_norm(ocr_text)
                                      for g in gold)),
                "abstained": bool(res.get("abstained")), "reason": res.get("reason"),
            }
        elif task == "docvqa":
            res = analyze_image(p, question=item["question"])
            golds = item.get("answers") or []
            if isinstance(golds, str):
                golds = [golds]
            pred = res.get("answer") or ""
            ocr_text = (res.get("ocr") or {}).get("text") or ""
            score = anls(pred, golds) if not res.get("abstained") else 0.0
            row = {
                "id": str(item.get("questionId")),
                "question": item["question"],
                "question_types": item.get("question_types") or [],
                "handwritten": "handwritten" in (item.get("question_types") or []),
                "gold": golds, "pred": pred[:1000],
                "ocr_text": ocr_text[:2000],
                "line_recall": int(any(norm(g) and norm(g) in norm(ocr_text)
                                      for g in golds)),
                "abstained": bool(res.get("abstained")), "reason": res.get("reason"),
                "anls": round(score, 6),
            }
        else:
            gold = sroie_fields(item.get("text") or "")
            res = analyze_image(p, question="")
            ocr = extract_ocr(load_image_input(p))
            fields = receipt_fields(ocr)
            pred = {
                "company": fields["company"] or
                           _answer_from_ocr_units(ocr, "What is the company name?")[0],
                "date": fields["date"] or
                        _answer_from_ocr_units(ocr, "What is the date?")[0],
                "address": fields["address"] or
                           _answer_from_ocr_units(ocr, "What is the address?")[0],
                "total": fields["total"] or _extract_receipt_total(res) or "",
            }
            hits = {k: int(ocr_norm(pred[k]) == ocr_norm(gold[k]) and bool(gold[k]))
                    for k in gold}
            row = {"gold": gold, "pred": pred, "hits": hits}
    finally:
        try:
            os.unlink(p)
            os.rmdir(td)
        except OSError:
            pass
    row["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return row


def summarize(task, rows):
    n = max(1, len(rows))
    lat = [r["ms"] for r in rows]
    lat_sorted = sorted(lat)
    per = {
        "n": len(rows),
        "latency_ms": {
            "mean": round(sum(lat) / n, 1),
            "p50": round(lat_sorted[n // 2], 1) if lat_sorted else 0.0,
            "p95": round(lat_sorted[min(n - 1, int(round(0.95 * (n - 1))))], 1) if lat_sorted else 0.0,
        },
    }
    if task == "ocrbench":
        per["accuracy"] = round(sum(r["exact"] for r in rows) / n, 4)
        per["line_recall"] = round(sum(r["line_recall"] for r in rows) / n, 4)
        per["abstain_rate"] = round(sum(r["abstained"] for r in rows) / n, 4)
        by = {}
        for r in rows:
            d = by.setdefault(r["dataset"], {"n": 0, "exact": 0, "line_recall": 0, "abstained": 0, "ms": 0.0})
            d["n"] += 1
            d["exact"] += r["exact"]
            d["line_recall"] += r["line_recall"]
            d["abstained"] += int(r["abstained"])
            d["ms"] += r["ms"]
        for d in by.values():
            d["exact"] = round(d["exact"] / d["n"], 4)
            d["line_recall"] = round(d["line_recall"] / d["n"], 4)
            d["abstain_rate"] = round(d["abstained"] / d["n"], 4)
            d["mean_ms"] = round(d["ms"] / d["n"], 1)
        per["per_dataset"] = by
    elif task == "docvqa":
        per["anls"] = round(sum(r["anls"] for r in rows) / n, 4)
        per["line_recall"] = round(sum(r["line_recall"] for r in rows) / n, 4)
        per["answered"] = sum(1 for r in rows if not r["abstained"])
        per["abstain_rate"] = round(sum(1 for r in rows if r["abstained"]) / n, 4)
        hw = [r for r in rows if r["handwritten"]]
        per["handwritten"] = {
            "n": len(hw),
            "anls": round(sum(r["anls"] for r in hw) / max(1, len(hw)), 4),
            "line_recall": round(sum(r["line_recall"] for r in hw)
                                 / max(1, len(hw)), 4),
            "abstain_rate": round(sum(1 for r in hw if r["abstained"]) / max(1, len(hw)), 4),
        }
        by = {}
        for r in rows:
            for t in (r.get("question_types") or ["others"]):
                d = by.setdefault(t, {"n": 0, "anls": 0.0})
                d["n"] += 1
                d["anls"] += r["anls"]
        for d in by.values():
            d["anls"] = round(d["anls"] / d["n"], 4)
        per["by_question_type"] = by
    else:
        fields = {k: round(sum(r["hits"][k] for r in rows) / n, 4)
                  for k in ("company", "date", "address", "total")}
        per["field_exact"] = fields
        per["mean_field_exact"] = round(sum(fields.values()) / len(fields), 4)
        per["all_four_exact"] = round(sum(1 for r in rows if all(r["hits"].values())) / n, 4)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["ocrbench", "docvqa", "sroie"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    htr = os.environ.get("HTR_MODE", "off")
    k, n = (int(x) for x in args.shard.split("/"))
    rows = load_rows(args.task)
    if args.limit:
        rows = rows[:args.limit]
    todo = []
    for i, item in enumerate(rows):
        if i % n != k:
            continue
        key = item_key(args.task, item, i)
        todo.append((i, key, item))
    done = set()
    if os.path.isfile(args.out):
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["key"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        for pos, (i, key, item) in enumerate(todo):
            if key in done:
                continue
            row = run_item(args.task, item)
            rec = {"key": key, "task": args.task, "mode": htr, "index": i, **row}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if pos % 10 == 0:
                print(f"{args.task} {htr} shard {k}/{n} {pos}/{len(todo)} {key} "
                      f"exact={row.get('exact')} anls={row.get('anls')} ms={row['ms']}",
                      flush=True)
    print(f"DONE {args.task} {htr} shard {k}/{n}", flush=True)


if __name__ == "__main__":
    main()
