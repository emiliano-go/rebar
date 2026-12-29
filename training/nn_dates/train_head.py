"""Train the date/time/number/unit tagger head on frozen e5-small-v2 token states.

Encoder: the served e5-small-v2 ONNX (onnxruntime, tokenizer.json). The e5 "query: " prefix is added
here. The head is numpy only (no torch): a 2-layer MLP over token states giving BIO tags, and a
linear unit classifier on the mean-pooled state giving asked_unit. Both come from one module.

Missing model files or packages raise immediately. --selftest-random-encoder is a plumbing check
only (whitespace tokens, fixed random vectors); it never produces a model you should use.

Usage:
  python3 train_head.py --encoder-dir DIR --train data/train.jsonl --heldout data/heldout.jsonl \
      --exam exam.jsonl --out-dir runs/nn_dates
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec import TAGS, TAG_INDEX, UNIT_INDEX, UNITS, LABELS, read_jsonl, resolve_spans  # noqa: E402

E5_PREFIX = "query: "


class OnnxE5Encoder:
    """e5-small-v2 ONNX: returns (token_states [T,D], char offsets [T]) per text."""

    def __init__(self, encoder_dir: str):
        d = Path(encoder_dir)
        model, tok_file = d / "model.onnx", d / "tokenizer.json"
        for p in (model, tok_file):
            if not p.is_file():
                raise SystemExit(f"missing encoder file: {p}")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise SystemExit(f"onnxruntime and tokenizers are required: {exc}")
        self.tok = Tokenizer.from_file(str(tok_file))
        self.sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def __call__(self, text: str):
        enc = self.tok.encode(E5_PREFIX + text)
        ids = np.array([enc.ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.sess.run(None, feed)[0][0]
        offsets = [(0, 0) if s == e else (s - len(E5_PREFIX), e - len(E5_PREFIX))
                   for s, e in enc.offsets]
        return hidden.astype(np.float32), offsets


class SelftestEncoder:
    """Plumbing check only: whitespace words, deterministic random vectors. Not a model."""

    dim = 64

    def __call__(self, text: str):
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        vecs = []
        for s, e in words:
            rng = np.random.default_rng(zlib.crc32(text[s:e].lower().encode()))
            vecs.append(rng.standard_normal(self.dim).astype(np.float32))
        hidden = np.stack(vecs) if vecs else np.zeros((0, self.dim), np.float32)
        return hidden, words


def token_gold(text: str, offsets, spans) -> list[int]:
    """BIO tag index per token. A token starting inside a span gets B at span start, I after."""
    tags = [TAG_INDEX["O"]] * len(offsets)
    for i, (ts, te) in enumerate(offsets):
        if te == ts:  # special token: masked out of the loss
            tags[i] = -1
    for s, e, lab in spans:
        first = True
        for i, (ts, te) in enumerate(offsets):
            if te == ts:
                continue
            if ts >= s and te <= e:
                tags[i] = TAG_INDEX[("B-" if first else "I-") + lab]
                first = False
    return tags


def featurize(rows, enc):
    feats = []
    for rec in rows:
        hidden, offsets = enc(rec["text"])
        if hidden.shape[0] == 0:
            continue
        spans = resolve_spans(rec["text"], rec["spans"])
        feats.append((hidden, token_gold(rec["text"], offsets, spans), UNIT_INDEX[rec["asked_unit"]],
                      rec["text"], offsets))
    return feats


class Head:
    """tag head: D -> H (tanh) -> T ; unit head: D (mean pool) -> U. Adam, numpy."""

    def __init__(self, dim: int, hidden: int = 256, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, 1 / np.sqrt(dim), (dim, hidden)).astype(np.float32),
            "b1": np.zeros(hidden, np.float32),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, len(TAGS))).astype(np.float32),
            "b2": np.zeros(len(TAGS), np.float32),
            "U": rng.normal(0, 1 / np.sqrt(dim), (dim, len(UNITS))).astype(np.float32),
            "c": np.zeros(len(UNITS), np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, hidden):
        a = np.tanh(hidden @ self.p["W1"] + self.p["b1"])
        tag_logits = a @ self.p["W2"] + self.p["b2"]
        pooled = hidden.mean(axis=0)
        unit_logits = pooled @ self.p["U"] + self.p["c"]
        return a, tag_logits, pooled, unit_logits

    def step(self, batch, lr=1e-3):
        g = {k: np.zeros_like(v) for k, v in self.p.items()}
        n_tok = 0
        for hidden, gold, unit, _, _ in batch:
            a, tl, pooled, ul = self.forward(hidden)
            # gold == -1 marks special tokens; they are masked out of the loss
            keep = np.array([x >= 0 for x in gold])
            y = np.array([max(x, 0) for x in gold])
            pt = _softmax(tl)
            dt = pt.copy()
            dt[np.arange(len(y)), y] -= 1
            dt *= keep[:, None]
            n_tok += keep.sum()
            g["W2"] += a.T @ dt
            g["b2"] += dt.sum(0)
            da = (dt @ self.p["W2"].T) * (1 - a * a)
            g["W1"] += hidden.T @ da
            g["b1"] += da.sum(0)
            pu = _softmax(ul)
            pu[unit] -= 1
            g["U"] += np.outer(pooled, pu)
            g["c"] += pu
        scale = 1.0 / max(1, n_tok)
        for k in g:
            g[k] *= scale
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def predict(self, hidden, offsets, text):
        _, tl, _, ul = self.forward(hidden)
        tags = tl.argmax(1)
        spans = decode_bio(text, offsets, tags)
        return spans, UNITS[int(ul.argmax())]


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def decode_bio(text, offsets, tags):
    spans, cur = [], None
    for (s, e), t in zip(offsets, tags):
        if e == s:
            continue
        name = TAGS[int(t)]
        if name == "O":
            if cur:
                spans.append(cur)
            cur = None
        elif name.startswith("B-") or cur is None or cur[2] != name[2:]:
            if cur:
                spans.append(cur)
            cur = [s, e, name[2:]]
        else:
            cur[1] = e
    if cur:
        spans.append(cur)
    return [(s, e, lab) for s, e, lab in spans]


def gold_spans(rec):
    return set(resolve_spans(rec["text"], rec["spans"]))


def evaluate(head, rows, enc):
    tp = {lab: 0 for lab in LABELS}
    fp = dict(tp)
    fn = dict(tp)
    unit_ok = 0
    for rec in rows:
        hidden, offsets = enc(rec["text"])
        if hidden.shape[0] == 0:
            continue
        pred, unit = head.predict(hidden, offsets, rec["text"])
        gold = gold_spans(rec)
        pset = set(pred)
        for sp in gold & pset:
            tp[sp[2]] += 1
        for sp in pset - gold:
            fp[sp[2]] += 1
        for sp in gold - pset:
            fn[sp[2]] += 1
        unit_ok += unit == rec["asked_unit"]
    report = {}
    for lab in LABELS:
        p = tp[lab] / max(1, tp[lab] + fp[lab])
        r = tp[lab] / max(1, tp[lab] + fn[lab])
        report[lab] = {"precision": round(p, 4), "recall": round(r, 4),
                       "f1": round(2 * p * r / max(1e-9, p + r), 4)}
    report["asked_unit_acc"] = round(unit_ok / max(1, len(rows)), 4)
    report["n"] = len(rows)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder-dir", default="")
    ap.add_argument("--selftest-random-encoder", action="store_true")
    ap.add_argument("--train", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-rows", type=int, default=0, help="cap train rows (dry run)")
    args = ap.parse_args()

    if args.selftest_random_encoder:
        enc = SelftestEncoder()
    elif args.encoder_dir:
        enc = OnnxE5Encoder(args.encoder_dir)
    else:
        raise SystemExit("pass --encoder-dir (served e5-small-v2 ONNX) or --selftest-random-encoder")

    train_rows = read_jsonl(args.train)
    if args.max_rows:
        train_rows = train_rows[: args.max_rows]
    held_rows = read_jsonl(args.heldout)
    exam_rows = read_jsonl(args.exam)

    train = featurize(train_rows, enc)
    dim = train[0][0].shape[1]
    head = Head(dim, seed=0)
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        order = rng.permutation(len(train))
        for i in range(0, len(order), args.batch):
            head.step([train[j] for j in order[i:i + args.batch]], lr=args.lr)
        print(f"epoch {ep + 1}/{args.epochs} done", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "head.npz", **head.p)
    res = {"heldout": evaluate(head, held_rows, enc), "exam": evaluate(head, exam_rows, enc),
           "train_rows": len(train_rows)}
    (out / "report.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
