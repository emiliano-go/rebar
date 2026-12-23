#!/usr/bin/env python3
"""Shared setup, timing and metric helpers for the 9-pillar benchmark."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import string
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PREPARED = "/data/agent-work/tmp/multibench-prepared"


def configure_env():
    """Pin this worktree and its built Rust artifacts before importing REBAR."""
    os.environ.setdefault("REBAR_TOTEM", "0")
    os.environ.setdefault("REBAR_DECODER", "0")
    os.environ.setdefault("REBAR_LEARN", "0")
    os.environ.setdefault("REBAR_SCHEDULE", "0")
    os.environ.setdefault("TMPDIR", "/data/agent-work/tmp")
    os.environ.setdefault("REBAR_OCR_CACHE_DIR", "/data/agent-work/tmp/ocr-cache")
    os.environ.setdefault("REBAR_MCP_HOME", "/home/eclipse/Documents/GitHub/rebar-mcp")
    os.environ.setdefault("REBAR_ORGAN_RS_BIN",
                          os.path.join(ROOT, "organ-rs/target/release/rebar-organ"))
    os.environ.setdefault("REBAR_DECODER_RS_LIB",
                          os.path.join(ROOT, "decoder-rs/target/release/librebar_decoder.so"))
    os.environ.setdefault("REBAR_FASTPATH_LIB",
                          os.path.join(ROOT, "core-rs/target/release/librebar_core.so"))
    for p in (ROOT, os.path.dirname(ROOT),
              os.path.join(ROOT, "organ/consumer"),
              os.path.join(ROOT, "organ"),
              os.path.join(ROOT, "tool_system"),
              os.path.join(ROOT, "model")):
        if p not in sys.path:
            sys.path.insert(0, p)


def pct(values, q):
    if not values:
        return 0.0
    xs = sorted(values)
    k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
    return round(float(xs[k]), 2)


def latency_summary(ms):
    return {"n": len(ms), "p50": pct(ms, 0.5), "p95": pct(ms, 0.95),
            "mean": round(sum(ms) / len(ms), 2) if ms else 0.0}


def rss_mb():
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    print("wrote %s" % path)


def load_prepared(name):
    with open(os.path.join(PREPARED, name), encoding="utf-8") as fh:
        return json.load(fh)


_INGEST = None
_ANSWER = None


def _qa_modules():
    global _INGEST, _ANSWER
    if _INGEST is None:
        configure_env()
        import ingest
        import consumer_extract
        _INGEST, _ANSWER = ingest, consumer_extract
    return _INGEST, _ANSWER


class Context:
    """A single isolated archive holding one benchmark document."""

    def __init__(self, text, name="document.txt"):
        configure_env()
        self.dir = tempfile.mkdtemp(prefix="mbctx_")
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(self.dir, "organ")
        os.environ["REBAR_DATA_ROOT"] = self.dir
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        ingest, _ = _qa_modules()
        self.doc, self.L, self.ctx = ingest.ingest_files([path])

    def ask(self, question, mode="span"):
        _, consumer_extract = _qa_modules()
        fn = (consumer_extract.answer_span if mode == "span"
              else consumer_extract.answer)
        t0 = time.perf_counter()
        status, value, span = fn(question, self.L, self.ctx)
        return status, value, span, (time.perf_counter() - t0) * 1000.0

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_PUNCT = set(string.punctuation)
_ARTICLE = re.compile(r"\b(a|an|the)\b", re.I)


def norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLE.sub(" ", s)
    return " ".join(s.split())


def em(pred, golds):
    p = norm(pred)
    return int(any(p == norm(g) for g in golds))


def f1(pred, golds):
    p = norm(pred).split()
    best = 0.0
    for g in golds:
        gt = norm(g).split()
        if not p and not gt:
            return 1.0
        if not p or not gt:
            continue
        common = 0
        rest = list(gt)
        for tok in p:
            if tok in rest:
                rest.remove(tok)
                common += 1
        if common == 0:
            continue
        prec = common / len(p)
        rec = common / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def number_norm(s):
    """DROP/TAT-QA style numeric comparison: strip commas, $, % and units."""
    s = str(s).lower().strip()
    s = s.replace(",", "").replace("$", "").replace("%", "")
    s = re.sub(r"\b(percent|percentage|dollars?|usd|million|billion)\b", "", s)
    s = s.strip()
    try:
        return "%.6f" % float(s)
    except ValueError:
        return norm(s)


def numeric_em(pred, golds):
    p = number_norm(pred)
    return int(any(p == number_norm(g) for g in golds))


def wilson(k, n, z=1.959963984540054):
    if not n:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]
