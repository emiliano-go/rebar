"""API-level before/after: one _dec.decode per text vs the unified row stream."""
import os
import sys
import time

sys.path.insert(0, "/data/agent-work/wt-impl-serving")
os.environ.setdefault("RB_THREADS", "1")
os.environ.setdefault(
    "REBAR_DECODER_RS_LIB",
    "/data/agent-work/tmp/serving-target/release/librebar_decoder.so")

from organ import decoder          # noqa: E402
from organ import decoder_decode   # noqa: E402

words = ["milk", "timer", "weather", "docs", "paper", "expenses", "meeting",
         "ring buffer", "calendar", "spanish", "shopping", "premix", "band"]
texts = []
for i in range(32):
    texts.append("add %s to my %s list for %d" % (
        words[i % len(words)], words[(i * 3) % len(words)], i))

max_new = 16
t0 = time.perf_counter()
serial = [decoder.decode(t, max_new=max_new) for t in texts]
serial_s = time.perf_counter() - t0

st = decoder._rust()
cap = int(os.environ.get("REBAR_SERVE_CAP", "64"))
st.serving(cap=cap)
os.environ["REBAR_SERVE_BATCH"] = "1"
t0 = time.perf_counter()
batched = decoder.decode_many(texts, max_new=max_new)
batch_s = time.perf_counter() - t0
stats = decoder_decode._SERVE_STATS
same = sum(1 for a, b in zip(serial, batched) if a == b)
print("requests=32 max_new=%d cap=%d" % (max_new, cap))
print("serial_s=%.3f serial_req_s=%.1f" % (serial_s, len(texts) / serial_s))
print("batch_s=%.3f batch_req_s=%.1f speedup=%.2fx"
      % (batch_s, len(texts) / batch_s, serial_s / batch_s))
print("stats", stats)
print("rows_per_step=%.2f rows_per_s=%.1f"
      % (stats.get("rows", 0) / max(1, stats.get("steps", 0)),
         stats.get("rows", 0) / batch_s))
print("exact_proposals=%d/%d" % (same, len(texts)))
for a, b in zip(serial, batched):
    if a != b:
        print("  differ:", repr(a), "!=", repr(b))
