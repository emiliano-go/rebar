"""Parity of the Rust unified row stream against one _dec.decode per text.

Usage: REBAR_DECODER_RS_LIB=... python3 serve_parity.py
"""
import os
import sys

sys.path.insert(0, "/data/agent-work/wt-impl-serving")
os.environ.setdefault("RB_THREADS", "1")
os.environ.setdefault(
    "REBAR_DECODER_RS_LIB",
    "/data/agent-work/tmp/serving-target/release/librebar_decoder.so")

from organ import decoder          # noqa: E402
from organ import decoder_decode   # noqa: E402

texts = [
    "add milk to my shopping list",
    "what is the weather in Montevideo",
    "remind me to call ana at 5",
    "calculate 12 * 7",
    "search the docs for ring buffer",
    "set a timer for ten minutes",
    "who wrote the paper on premix",
    "translate hello into spanish",
]

serial = [decoder.decode(t, max_new=16) for t in texts]
os.environ["REBAR_SERVE_BATCH"] = "1"
batched = decoder.decode_many(texts, max_new=16)
print("serial :", serial)
print("batched:", batched)
print("stats  :", decoder_decode._SERVE_STATS)
same = sum(1 for a, b in zip(serial, batched) if a == b)
print("exact  :", same, "/", len(texts))
assert same == len(texts), "serving path changed the proposal"
