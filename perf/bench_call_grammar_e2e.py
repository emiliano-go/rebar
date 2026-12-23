"""End-to-end decode-step benchmark: Python vs Rust grammar mask.

Loads the shipped pointer-copy head, runs greedy generation with the call
grammar once per backend, and reports total and per-generated-token time. This
is the number that matters for BFCL: the grammar mask is only one part of a
decode step, but it used to be the dominant one.

Example::

    python perf/bench_call_grammar_e2e.py \
        --checkpoint models/pointer_copy_gen_head/pointer_copy_head_v2.pt \
        --tokenizer .cache/modernbert-base
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead  # noqa: E402
from model.schema_call_decoder import build_call_grammar, token_pieces  # noqa: E402

SPECS = [
    {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "units": {"type": "string", "enum": ["c", "f"]},
                "count": {"type": "integer"},
            },
            "required": ["location"],
        },
    },
    {
        "name": "search_docs",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    pieces = token_pieces(tok)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = PointerCopyConfig(**ck["config"])
    head = PointerCopyGenHead(cfg)
    head.load_state_dict(ck["state_dict"], strict=True)
    head.eval()

    torch.manual_seed(0)
    enc_hidden = torch.randn(1, 48, cfg.enc_dim)
    src_ids = torch.randint(3, cfg.vocab_size, (1, 48))
    src_mask = torch.ones(1, 48, dtype=torch.long)
    copy_mask = torch.ones(1, 48, dtype=torch.bool)

    def run(backend: str):
        os.environ["REBAR_GRAMMAR_BACKEND"] = backend
        grammar = build_call_grammar(
            "weather in Paris in celsius, 42 results", SPECS, pieces,
            eos_token_id=tok.sep_token_id)
        t0 = time.perf_counter()
        out = head.generate(
            enc_hidden=enc_hidden, src_input_ids=src_ids,
            src_attention_mask=src_mask, copy_source_mask=copy_mask,
            max_new_tokens=args.max_new, grammar=grammar,
            eos_token_id=tok.sep_token_id)
        dt = (time.perf_counter() - t0) * 1000.0
        n = out["token_ids"].shape[1]
        text = tok.decode(out["token_ids"][0].tolist(), skip_special_tokens=True)
        return dt, n, text, type(grammar).__name__

    run("python")  # warm up lazy pieces / caches
    for backend in ("python", "rust"):
        best = None
        last = None
        for _ in range(max(1, args.repeats)):
            last = run(backend)
            best = last[0] if best is None else min(best, last[0])
        dt, n, text, cls = last
        print("%-6s grammar=%-22s tokens=%2d total=%8.1f ms per-step=%7.2f ms %r" % (
            backend, cls, n, best, best / max(1, n), text[:60]))


if __name__ == "__main__":
    main()
