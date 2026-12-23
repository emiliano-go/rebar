"""Benchmark the Python vs Rust CallGrammar blocked-token mask.

The grammar mask runs once per decode step over the whole vocabulary, so it
dominates structured generation on a 50k vocab. This measures one mask call per
step along a scripted call, for the Python reference FSM and the Rust
implementation behind ``rb_grammar_blocked_mask``.

Examples::

    # real ModernBERT tokenizer
    python perf/bench_call_grammar_mask.py \
        --tokenizer /path/to/.cache/modernbert-base

    # synthetic 50k vocabulary, no tokenizer needed
    python perf/bench_call_grammar_mask.py --vocab 50257
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.call_grammar_rust import RustCallGrammar, rust_grammar_available  # noqa: E402
from model.pointer_copy_gen_head import (  # noqa: E402
    CallGrammar,
    CallGrammarSpec,
    ToolParam,
    ToolSpec,
)

CALL_TEXT = "<call>@0(location='Paris', units='c', count=42, exact=True)</call>"

BASE_PIECES = [
    "<pad>", "<bos>", "<eos>", "<call>", "</call>", "<none>", " ", "\n", "\t",
    "@0", "@1", "(", ")", "=", ",", "'", '"', "\\", "{", "}", "[", "]",
    "location", "units", "count", "exact", "payload", "Paris", "c", "f",
    "42", "9", "True", "False", "None", "tool_0", "tool_1", "tool_2", "tool_3",
    "tool_4", "tool_5", "tool_6", "tool_7", "<", ">", "/", "call", "='", "')",
    "')", "</", "'>", "')</call>",
]


def synthetic_pieces(n: int) -> list[str]:
    """A deterministic 50k-ish vocabulary of short byte-level pieces."""
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        "_-.,'\"()[]{}:;!?/\\\n\t@<>="
    )
    pieces = list(BASE_PIECES)
    seen = set(pieces)
    i = 0
    while len(pieces) < n:
        k = i
        chars = []
        for _ in range(1 + (i % 7)):
            chars.append(alphabet[k % len(alphabet)])
            k //= len(alphabet)
        piece = "".join(chars)
        if piece not in seen:
            seen.add(piece)
            pieces.append(piece)
        i += 1
    return pieces


def pieces_from_tokenizer(path: str) -> list[str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    return [
        tok.decode([tid], skip_special_tokens=False)
        for tid in range(len(tok))
    ]


def drive_ids(grammar, text: str, pieces: list[str], eos: int,
              limit: int = 16) -> list[int]:
    """Longest grammar-allowed piece that still spells ``text``, step by step."""
    index: dict[str, int] = {}
    for tid, piece in enumerate(pieces):
        if piece and piece not in index:
            index[piece] = tid
    out: list[int] = []
    pos = 0
    while pos < len(text):
        mask = grammar.get_blocked_mask(eos_token_id=eos)
        for n in range(min(limit, len(text) - pos), 0, -1):
            tid = index.get(text[pos:pos + n])
            if tid is not None and not mask[tid]:
                out.append(tid)
                grammar.advance(tid)
                pos += n
                break
        else:
            raise SystemExit(f"grammar cannot spell {text[pos:pos + 8]!r}")
    return out


def make_spec(pieces: list[str]) -> CallGrammarSpec:
    tools = [
        ToolSpec("tool_%d" % i, (
            ToolParam("location", ("string",), required=True),
            ToolParam("units", ("string",), enum=("c", "f")),
            ToolParam("count", ("integer", "number")),
            ToolParam("exact", ("boolean", "null")),
            ToolParam("payload", ("object",)),
        ))
        for i in range(8)
    ]
    return CallGrammarSpec(
        tools=tools,
        pieces=pieces,
        query_text="weather in Paris 42 degrees",
        eos_token_id=2,
    )


def time_walk(grammar, ids: list[int], eos: int) -> list[float]:
    times = []
    for tid in ids:
        t0 = time.perf_counter()
        mask = grammar.get_blocked_mask(eos_token_id=eos)
        times.append((time.perf_counter() - t0) * 1000.0)
        if mask[tid]:
            raise SystemExit(f"token {tid} blocked mid-walk; driver is wrong")
        grammar.advance(tid)
    return times


def summarize(name: str, ms: list[float]) -> None:
    ordered = sorted(ms)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    print(
        "%-6s steps=%3d mean=%8.3f ms median=%8.3f ms p95=%8.3f ms max=%8.3f ms"
        % (name, len(ms), statistics.mean(ms), statistics.median(ms), p95, max(ms))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="", help="HF tokenizer dir (default: synthetic vocab)")
    ap.add_argument("--vocab", type=int, default=50257, help="synthetic vocabulary size")
    args = ap.parse_args()

    pieces = (
        pieces_from_tokenizer(args.tokenizer)
        if args.tokenizer
        else synthetic_pieces(args.vocab)
    )
    spec = make_spec(pieces)
    eos = 2

    py = CallGrammar(spec)
    ids = drive_ids(py, CALL_TEXT, pieces, eos)
    print(f"vocab={len(pieces)} steps={len(ids)} text={CALL_TEXT!r}")
    py.reset()
    py_ms = time_walk(py, ids, eos)
    summarize("python", py_ms)

    if not rust_grammar_available():
        print("rust: librebar_decoder.so with the grammar ABI not found; "
              "build with `cd decoder-rs && cargo build --release --lib`")
        return
    rs = RustCallGrammar(spec)
    rs.reset()
    rs_ms = time_walk(rs, ids, eos)
    summarize("rust", rs_ms)
    print("speedup: %.1fx on mean mask time" % (statistics.mean(py_ms) / statistics.mean(rs_ms)))


if __name__ == "__main__":
    main()
