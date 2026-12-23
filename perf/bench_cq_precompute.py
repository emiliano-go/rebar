"""Benchmark per-source vs batched CQ encoding for the schema-call precompute.

`training/train_schema_call_decoder_cq.py` turns each source into encoder
hidden states before training. The old path paid one `rb_cq_encode_states`
crossing per source; `rb_cq_encode_batch` encodes a whole chunk in one call
and `CqCoreBackend.encode_states_batch` returns numpy views instead of
millions of Python float objects.

Example::

    python perf/bench_cq_precompute.py \
        --encoder /path/modernbert_4head_cq4.rbcq \
        --tokenizer /path/.cache/modernbert-base/tokenizer.json \
        --sources 128 --chunks 8 16 32 64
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

from organ.cq_core_backend import CqCoreBackend  # noqa: E402

CORPUS = (
    "get_weather(location: string*, units: string[c|f], count: integer) - "
    "Return the weather for a location. search_docs(query: string*, limit: "
    "integer, filters: object) - Search the documentation index. send_email("
    "to: string*, subject: string, body: string, cc: string[]) - Send mail. "
    "create_event(title: string*, start: string*, end: string, attendees: "
    "string[]) - Add a calendar event. The user asks about Paris in Celsius "
    "and wants exactly 42 results from the tool. Another sentence keeps the "
    "source long enough to look like a real BFCL prompt with eight tools. "
)


def build_sequences(backend, n: int, lengths: list[int]) -> list[list[int]]:
    tok = backend.tok
    text = CORPUS * 8
    core, _offsets = tok.encode_with_offsets(text, max_tokens=max(lengths) + 8)
    cls_id = int(getattr(tok, "cls_id", 50281))
    sep_id = int(getattr(tok, "sep_id", 50282))
    seqs = []
    for i in range(n):
        n_tok = lengths[i % len(lengths)]
        body = core[:max(1, n_tok - 2)]
        seqs.append([cls_id] + list(body) + [sep_id])
    return seqs


def time_loop(backend, seqs: list[list[int]]) -> float:
    t0 = time.perf_counter()
    out = []
    for ids in seqs:
        states = backend.encode_states(ids)
        out.append(states)
    return time.perf_counter() - t0


def time_batch(backend, seqs: list[list[int]], chunk: int) -> float:
    t0 = time.perf_counter()
    out = []
    for start in range(0, len(seqs), chunk):
        out.extend(backend.encode_states_batch(seqs[start:start + chunk]))
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--lib", default=str(
        ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"))
    ap.add_argument("--sources", type=int, default=128)
    ap.add_argument("--chunks", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 384, 512])
    args = ap.parse_args()

    backend = CqCoreBackend(Path(args.encoder), Path(args.tokenizer),
                            lib_path=Path(args.lib))
    seqs = build_sequences(backend, args.sources, args.lengths)
    print("sources=%d tokens=%d d_model=%d" % (
        len(seqs), sum(len(s) for s in seqs), backend.d_model))

    # Correctness: one chunk must match the per-source path bit for bit.
    sample = seqs[:min(8, len(seqs))]
    batched = backend.encode_states_batch(sample)
    for ids, got in zip(sample, batched):
        want = backend.encode_states(ids)
        got_flat = got.reshape(-1).tolist()
        if got_flat != want:
            raise SystemExit("batched states differ from per-source states")
    print("parity: batched == per-source (first %d sources)" % len(sample))

    loop_s = time_loop(backend, seqs)
    print("per-source loop: %8.3f s  (%7.2f ms/source)" % (
        loop_s, 1000.0 * loop_s / len(seqs)))
    for chunk in args.chunks:
        batch_s = time_batch(backend, seqs, chunk)
        print("batch chunk=%3d: %8.3f s  (%7.2f ms/source)  speedup %.2fx" % (
            chunk, batch_s, 1000.0 * batch_s / len(seqs), loop_s / batch_s))
    backend.close()


if __name__ == "__main__":
    main()
