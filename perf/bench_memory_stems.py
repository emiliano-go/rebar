#!/usr/bin/env python3
"""Memory-reader stem benchmark: Python rule vs the Rust batch.

Measures the personal-memory reader on a generated 400-turn archive, with the
Rust stem batch (organ-rs `rb_mem_stem_sets_many`) forced on and off in the
same process, so the two numbers see the same machine state.

    python3 perf/bench_memory_stems.py

The work is real reader work: `_stem_sets`, `_idf`, `rank_evidence` and a
whole `memory_span` query, each repeated and reported as a median of CPU
seconds. `REBAR_FASTPATH=0` makes the "rust" column fall back too (the two
columns then agree, which is the opt-out check, not a benchmark).
"""
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import organ.consumer.memory_evidence as me  # noqa: E402
from organ.consumer.consumer_memory import memory_span  # noqa: E402

REPS = int(os.environ.get("REBAR_BENCH_REPS") or 10)
SPANS = int(os.environ.get("REBAR_BENCH_SPANS") or 20)


def archive(turns=400):
    lines = ["### s000.md (text)"]
    for i in range(turns):
        lines.append("# %d/%02d/01 (Mon) 10:00" % (2023 + i % 2, 1 + i % 12))
        lines.append("User: My friend Alice lives in Seattle and owns %d "
                     "bikes." % (i % 9 + 1))
        lines.append("Assistant: Noted that Alice is in Seattle.")
    return "\n".join(lines)


def median_ms(fn, reps=REPS):
    xs = []
    for _ in range(reps):
        t = time.process_time()
        fn()
        xs.append(time.process_time() - t)
    return statistics.median(xs) * 1e3


def main():
    lib = me._mem_lib()
    if lib is None:
        print("SKIP: librebar_organ.so not built "
              "(cargo build --release --manifest-path organ-rs/Cargo.toml)")
        return 0
    doc = archive()
    sents = me._sentence_segments(me.parse_archive(doc))
    texts = [s[2] for s in sents]
    qa = me.analyze("Where does my friend Alice live?")
    lib_state = (me._MEM_LIB, me._MEM_TRIED)

    def mode(rust):
        if rust:
            me._MEM_LIB, me._MEM_TRIED = lib_state
        else:
            me._MEM_LIB, me._MEM_TRIED = None, True

    def rank_rust():
        ss = me._stem_sets(texts)
        return me.rank_evidence(sents, qa, me._idf(sents, ss), stem_sets=ss)

    def rank_py():
        return me.rank_evidence(sents, qa, me._idf(sents))

    rows = []
    for name, rust_fn, py_fn in (
        ("stem_sets (%d sentences)" % len(texts),
         lambda: me._stem_sets(texts), lambda: me._stem_sets(texts)),
        ("idf", lambda: me._idf(sents, me._stem_sets(texts)),
         lambda: me._idf(sents)),
        ("rank_evidence (idf+rank)", rank_rust, rank_py),
        ("memory_span x%d" % SPANS, lambda: [
            memory_span(q, doc) for q in
            ["Where does my friend Alice live?"] * SPANS], lambda: [
            memory_span(q, doc) for q in
            ["Where does my friend Alice live?"] * SPANS]),
    ):
        mode(True)
        rust = median_ms(rust_fn)
        mode(False)
        py = median_ms(py_fn)
        rows.append((name, py, rust))
    me._MEM_LIB, me._MEM_TRIED = lib_state

    print("%-26s %10s %10s %8s" % ("workload", "python ms", "rust ms", "speedup"))
    for name, py, rust in rows:
        print("%-26s %10.2f %10.2f %7.2fx" % (name, py, rust, py / rust))
    return 0


if __name__ == "__main__":
    sys.exit(main())
