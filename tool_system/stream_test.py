#!/usr/bin/env python3
"""Streaming gates: Rust bytes reach a consumer as complete UTF-8 text.

Hermetic: a fake Rust stepper supplies a known byte sequence, so the suite
runs without a checkpoint or the native library. The routing gate stubs the
backend choice and makes SlowStepper loudly unreachable, which is exactly the
regression the 2048-byte cap used to cause.

Run: .venv/bin/python tool_system/stream_test.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

import organ.decoder as D  # noqa: E402
import organ.kvcache as K  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


class FakeRust:
    """The slice of the Rust stepper _decode_rust uses, over fixed bytes."""
    can_pick = True

    def __init__(self, payload):
        self.bytes = list(payload) + [D.EOT]

    def chunk_pick(self, prompt, mask):
        return self.bytes.pop(0), 0.0

    def pick(self, token, mask):
        return self.bytes.pop(0), 0.0


def run(payload, emit):
    marks = []

    def sink(text):
        marks.append(("chunk", time.perf_counter()))
        emit(text)

    out = D._decode_rust(FakeRust(payload), [D.EOT], None, 64, emit=sink)
    marks.append(("return", time.perf_counter()))
    return out, marks


def main():
    print("streaming: first chunk before completion, never a split character")
    text = "h\u00e9\U0001F60A"
    chunks = []
    out, marks = run(text.encode("utf-8"), chunks.append)
    gate("the streamed text joins to the complete answer",
         "".join(chunks) == text, chunks)
    gate("every chunk is a complete UTF-8 string",
         all(c.encode("utf-8").decode("utf-8") == c for c in chunks), chunks)
    gate("a multi-byte character arrives in more than one model call",
         len(chunks) < len(text.encode("utf-8")), chunks)
    gate("the first SSE-able chunk arrives before the decode returns",
         marks[0][0] == "chunk" and marks[0][1] < marks[-1][1], marks)

    buffered = D._decode_rust(FakeRust(text.encode("utf-8")), [D.EOT], None, 64)
    gate("a non-streaming call returns one complete answer",
         buffered == text, buffered)

    from rebar_api import _content_chunks
    long = ("H\u00e9llo \U0001F60A " * 20).strip()
    parts = _content_chunks(long)
    gate("SSE content chunks are UTF-8 complete and lose nothing",
         "".join(parts) == long
         and all(p.encode("utf-8").decode("utf-8") == p for p in parts), parts)
    gate("an empty answer still has one SSE content chunk",
         _content_chunks("") == [""], _content_chunks(""))

    print("routing: a prompt above the old cap stays on the Rust path")
    calls = []
    saved = (D.backend, D._rust, D._decode_rust, K.SlowStepper)

    class Slow:
        def __init__(self, *a, **k):
            raise AssertionError("SlowStepper was reached")

    D.backend = lambda: "rust"
    D._rust = lambda: object()
    D._decode_rust = lambda st, prompt, fsm, max_new, emit=None: (
        calls.append(len(prompt)) or "draft")
    K.SlowStepper = Slow
    try:
        prompt = [D.EOT] + [32] * 2041 + list(D.TOOL_PREFIX)  # 2049 bytes
        out = D._decode("", 4, False, prompt_ids=prompt)
        gate("a 2049-byte prompt is served by _decode_rust",
             calls == [2049] and out == "draft", (calls, out))
        calls.clear()
        too_long = [D.EOT] + [32] * 8185 + list(D.TOOL_PREFIX)  # 8193 bytes
        out = D._decode("", 4, False, prompt_ids=too_long)
        gate("a prompt past the port's 8192 ceiling is refused, not slowed",
             out == "" and calls == [], (calls, out))
    finally:
        D.backend, D._rust, D._decode_rust, K.SlowStepper = saved

    print("%s: %d gate(s) failed"
          % ("STREAM-FAILED" if FAILS else "STREAM-OK", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
