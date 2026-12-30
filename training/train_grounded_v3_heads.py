#!/usr/bin/env python3
"""Candidate A: adapt reader/ranker/verifier heads over frozen existing backbones.

Uses open_data_v3 only (firewalled). Backbone weights are frozen
(encoder_lr=0); only the serving head weights are updated and written into a
scratch candidate folder. No benchmark/diagnostic data is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training import firewall  # noqa: E402
from training import rust_fit  # noqa: E402

READER = ROOT / "models" / "rust" / "reader"
RANKER = ROOT / "models" / "rust" / "ranker"
VERIFIER = ROOT / "models_rust_new" / "verifier"
DATA = Path("/data/agent-work/grounded_training/open_data_v3.jsonl")
OUT = Path("/data/agent-work/grounded_training/candidate_a")


def _state(folder: Path) -> dict:
    state = {}
    for key, value in load_file(folder / "model.safetensors").items():
        key = key.removeprefix("bert.").removeprefix("roberta.")
        state["encoder." + key] = value
    for key, value in load_file(folder / "head.safetensors").items():
        state[key] = value
    if "pooler.weight" in state:
        state["encoder.pooler.dense.weight"] = state.pop("pooler.weight")
        state["encoder.pooler.dense.bias"] = state.pop("pooler.bias")
    if "qa_outputs.weight" in state:
        state["span.weight"] = state.pop("qa_outputs.weight")
        state["span.bias"] = state.pop("qa_outputs.bias")
    return state


def _tok(folder: Path, max_len: int) -> Tokenizer:
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_len, strategy="only_second")
    return tok


def _row(enc) -> dict:
    return {"i": enc.ids, "t": enc.type_ids}


def _sentence_spans(context: str) -> list[tuple[int, int, str]]:
    out = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", context):
        seg = context[start:m.start()].strip()
        if seg:
            s = context.find(seg, start)
            out.append((s, s + len(seg), seg))
        start = m.end()
    seg = context[start:].strip()
    if seg:
        s = context.find(seg, start)
        out.append((s, s + len(seg), seg))
    return out


def _gold(row: dict) -> tuple[int, int, str] | None:
    spans = row.get("gold_spans") or []
    if not spans:
        return None
    span = spans[0]
    start, end = span.get("start"), span.get("end")
    text = str(span.get("text") or "")
    if not isinstance(start, int) or not isinstance(end, int) or end <= start:
        ctx = str(row.get("context") or "")
        start = ctx.find(text)
        if start < 0:
            return None
        end = start + len(text)
    return start, end, text


def _gold_sentence(row: dict, gold: tuple[int, int, str]) -> str:
    context = str(row.get("context") or "")
    for start, end, text in _sentence_spans(context):
        if start <= gold[0] and gold[1] <= end:
            return text
    return context


def _reader_examples(rows: list[dict], tok: Tokenizer, max_len: int,
                     limit: int) -> list[tuple[str, str, int, int]]:
    out = []
    for row in rows:
        gold = _gold(row)
        if not gold:
            continue
        q = str(row.get("question") or "")
        ctx = str(row.get("context") or "")
        enc = tok.encode(q, ctx)
        inside = [i for i, side in enumerate(enc.sequence_ids)
                  if side == 1 and enc.offsets[i][0] < gold[1] and enc.offsets[i][1] > gold[0]]
        if not inside:
            continue
        out.append((q, ctx, inside[0], inside[-1]))
        if len(out) >= limit:
            break
    return out


def _pair_examples(rows: list[dict], tok: Tokenizer, limit: int):
    positives: list[tuple[str, str]] = []
    easy_negatives: list[tuple[str, str]] = []
    hard_negatives: list[tuple[str, str]] = []
    for row in rows:
        gold = _gold(row)
        q = str(row.get("question") or "")
        ctx = str(row.get("context") or "")
        if not q or not ctx:
            continue
        sents = _sentence_spans(ctx)
        if gold:
            gold_sent = _gold_sentence(row, gold)
            positives.append((q, gold_sent))
            for _s, _e, text in sents:
                if text != gold_sent:
                    easy_negatives.append((q, text))
        else:
            for _s, _e, text in sents[:3]:
                hard_negatives.append((q, text))
    rng = random.Random(20261230)
    rng.shuffle(positives)
    rng.shuffle(easy_negatives)
    rng.shuffle(hard_negatives)
    positives = positives[:limit]
    max_negatives = max(limit, len(positives))
    negatives = hard_negatives[:max_negatives]
    negatives.extend(easy_negatives[:max_negatives - len(negatives)])
    rng.shuffle(negatives)
    return positives, negatives


def _binary_batches(pos, neg, tok: Tokenizer, batch_size: int, steps: int, seed: int):
    rows = [(q, s, 1.0) for q, s in pos] + [(q, s, 0.0) for q, s in neg]
    rng = random.Random(seed)
    positive_weight = max(1.0, (len(neg) / max(1, len(pos))))

    def make():
        rng.shuffle(rows)
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            if not chunk:
                continue
            encoded = [tok.encode(q, s) for q, s, _ in chunk]
            yield [{
                "kind": "binary", "head": "classifier", "first": True,
                "positive": positive_weight,
                "gold": [label for _q, _s, label in chunk],
                "rows": [_row(e) for e in encoded],
            }]
    produced = 0
    while produced < steps:
        for batch in make():
            yield batch
            produced += 1
            if produced >= steps:
                return


def _span_batches(examples, tok: Tokenizer, batch_size: int, steps: int, seed: int):
    rng = random.Random(seed)
    examples = list(examples)

    def make():
        rng.shuffle(examples)
        for i in range(0, len(examples), batch_size):
            chunk = examples[i:i + batch_size]
            if not chunk:
                continue
            rows, gold = [], []
            for q, ctx, s, e in chunk:
                enc = tok.encode(q, ctx)
                rows.append({"i": enc.ids, "t": enc.type_ids,
                             "s": [int(x == 1) for x in enc.sequence_ids]})
                gold.append([s, e])
            yield [{"kind": "spans", "rows": rows, "gold": gold}]
    produced = 0
    while produced < steps:
        for batch in make():
            yield batch
            produced += 1
            if produced >= steps:
                return


def _write_candidate(original: Path, target: Path, head: dict) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        link = target / name
        if not link.exists():
            link.symlink_to(original / name)
    save_file(head, target / "head.safetensors")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reader-steps", type=int, default=0)
    ap.add_argument("--ranker-steps", type=int, default=0)
    ap.add_argument("--verifier-steps", type=int, default=0)
    ap.add_argument("--reader-dir", type=Path, default=READER)
    ap.add_argument("--ranker-dir", type=Path, default=RANKER)
    ap.add_argument("--verifier-dir", type=Path, default=VERIFIER)
    args = ap.parse_args()
    reader_dir, ranker_dir, verifier_dir = args.reader_dir, args.ranker_dir, args.verifier_dir
    data = firewall.assert_open_path(args.data, "Candidate A training")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("split") == "train"]
    for row in rows:
        firewall.assert_open_row(row, "Candidate A training")
    answerable = [r for r in rows if r.get("gold_spans")]
    rng = random.Random(20261230)
    rng.shuffle(answerable)
    answerable = answerable[:320]
    rsteps = args.reader_steps or args.steps
    ksteps = args.ranker_steps or args.steps
    vsteps = args.verifier_steps or args.steps

    reader_tok = _tok(reader_dir, 192)
    ranker_tok = _tok(ranker_dir, 256)
    verifier_tok = _tok(verifier_dir, 256)
    reader_examples = _reader_examples(answerable, reader_tok, 192, 240)
    rpos, rneg = _pair_examples(rows, ranker_tok, 320)
    vpos, vneg = _pair_examples(rows, verifier_tok, 320)
    print(json.dumps({"reader_examples": len(reader_examples),
                      "ranker_pos": len(rpos), "ranker_neg": len(rneg),
                      "verifier_pos": len(vpos), "verifier_neg": len(vneg),
                      "steps": [rsteps, ksteps, vsteps]}), flush=True)

    reader_state = _state(reader_dir)
    reader_out = rust_fit.fit(
        reader_state,
        _span_batches(reader_examples, reader_tok, args.batch, rsteps, 101),
        encoder_lr=0.0, head_lr=2e-3, steps=rsteps, clip=1.0)
    reader_head = {
        "qa_outputs.weight": reader_out["span.weight"],
        "qa_outputs.bias": reader_out["span.bias"],
    }
    reader_target = args.out / "models" / "rust" / "reader"
    _write_candidate(reader_dir, reader_target, reader_head)
    print("reader head saved", reader_target, flush=True)

    ranker_state = _state(ranker_dir)
    ranker_orig_head = load_file(ranker_dir / "head.safetensors")
    ranker_out = rust_fit.fit(
        ranker_state, _binary_batches(rpos, rneg, ranker_tok, args.batch, ksteps, 202),
        encoder_lr=0.0, head_lr=2e-3, steps=ksteps, clip=1.0)
    ranker_head = {
        "pooler.weight": ranker_orig_head["pooler.weight"],
        "pooler.bias": ranker_orig_head["pooler.bias"],
        "classifier.weight": ranker_out["classifier.weight"],
        "classifier.bias": ranker_out["classifier.bias"],
    }
    ranker_target = args.out / "models" / "rust" / "ranker"
    _write_candidate(ranker_dir, ranker_target, ranker_head)
    print("ranker head saved", ranker_target, flush=True)

    verifier_state = _state(verifier_dir)
    verifier_orig_head = load_file(verifier_dir / "head.safetensors")
    verifier_out = rust_fit.fit(
        verifier_state, _binary_batches(vpos, vneg, verifier_tok, args.batch, vsteps, 303),
        encoder_lr=0.0, head_lr=2e-3, steps=vsteps, clip=1.0)
    verifier_head = {
        "pooler.weight": verifier_orig_head["pooler.weight"],
        "pooler.bias": verifier_orig_head["pooler.bias"],
        "classifier.weight": verifier_out["classifier.weight"],
        "classifier.bias": verifier_out["classifier.bias"],
    }
    verifier_target = args.out / "models_rust_new" / "verifier"
    _write_candidate(verifier_dir, verifier_target, verifier_head)
    print("verifier head saved", verifier_target, flush=True)

    manifest = {
        "candidate": args.out.name,
        "data": str(data),
        "data_sha256": _hash(data),
        "train_rows": len(rows),
        "hard_negative_rows": sum(1 for row in rows if not row.get("gold_spans")),
        "examples": {"reader": len(reader_examples), "ranker_pos": len(rpos),
                     "ranker_neg": len(rneg), "verifier_pos": len(vpos),
                     "verifier_neg": len(vneg)},
        "steps": {"reader": rsteps, "ranker": ksteps, "verifier": vsteps},
        "encoder_lr": 0.0,
        "head_lr": 2e-3,
        "heads": {
            "reader": _hash(reader_target / "head.safetensors"),
            "ranker": _hash(ranker_target / "head.safetensors"),
            "verifier": _hash(verifier_target / "head.safetensors"),
        },
        "backbones": "frozen original serving weights",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
