"""Shared KV prefix across composed sections (organ/decoder.decode_prompts).

The compose prompts for several sections share one instruction head. This
suite proves that prefilling it once and restoring the snapshot before each
tail is byte-identical to prefilling every prompt from scratch, that the
prefix really is prefilled once (the stepper's token counter), and that a
refused restore falls back to a full prefill instead of emitting other bytes.

Run: .venv/bin/python tool_system/kv_prefix_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
os.environ.setdefault("REBAR_TOTEM", "0")
if not os.environ.get("REBAR_INTENT_CKPT"):
    _shipped = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
    if os.path.exists(_shipped):
        os.environ["REBAR_INTENT_CKPT"] = _shipped

from organ import decoder as D  # noqa: E402

fails = 0


def gate(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg
          + (("  " + str(detail)) if not ok else ""))
    if not ok:
        fails += 1


def serial(prompts, max_new):
    """The old path: every prompt prefilled from scratch."""
    out = []
    for p in prompts:
        D._CACHE.clear()
        out.append(D.decode_prompt(p, max_new=max_new))
    return out


if not (D.available() and D.runnable()) or D.backend() != "rust":
    print("SKIP kv prefix: the Rust decoder is not available here")
    sys.exit(0)
st = D._rust()
if st is None or not st.can_pick or not st.can_snapshot:
    print("SKIP kv prefix: this library has no snapshot support")
    sys.exit(0)

PREFIX = [D.EOT] + list(
    b"Write one short transition paragraph connecting these two passages. "
    b"Use only facts stated in them.\n\nPassage A: ")
TAIL_A = list(b"Alpha began in 2010 with three staff.\n"
              b"Passage B: Beta expanded into Europe in 2015.\nTransition:")
TAIL_B = list(b"Beta grew its network to nine countries.\n"
              b"Passage B: Gamma opened a lab in 2018.\nTransition:")
PROMPTS = [PREFIX + TAIL_A, PREFIX + TAIL_B, list(PREFIX)]
MAX_NEW = 24

# 1. Byte-identical output, three prefix/tail pairs, one with an empty tail.
D._CACHE.clear()
shared = D.decode_prompts(PROMPTS, max_new=MAX_NEW)
fresh = serial(PROMPTS, MAX_NEW)
gate("three pairs (one empty tail): shared == fresh, byte for byte",
     shared == fresh, (shared, fresh))
gate("the empty-tail pair really has no tail",
     PROMPTS[2] == PREFIX, len(PROMPTS[2]))

# 2. The prefix is prefilled once for the two-section prompts.
calls0, toks0 = st.prefill_calls, st.prefill_tokens
stats0 = D.prefix_stats()
D.decode_prompts(PROMPTS, max_new=MAX_NEW)
calls = st.prefill_calls - calls0
toks = st.prefill_tokens - toks0
stats = {k: D.prefix_stats()[k] - stats0[k] for k in stats0}
want_toks = len(PREFIX) + len(TAIL_A) + len(TAIL_B)
gate("prefix prefilled once: %d prefill call(s), %d token(s)"
     % (calls, toks), calls == 3 and toks == want_toks
     and stats["prefix_prefills"] == 1 and stats["fallbacks"] == 0,
     (calls, toks, want_toks, stats))
# The old path prefills every prompt whole, so it pays the prefix twice.
D._CACHE.clear()
calls0, toks0 = st.prefill_calls, st.prefill_tokens
serial(PROMPTS[:2], MAX_NEW)
serial_toks = st.prefill_tokens - toks0
gate("without reuse the prefix is paid per prompt (%d vs %d tokens)"
     % (serial_toks, toks), serial_toks == len(PROMPTS[0]) + len(PROMPTS[1]))

# 3. A forced restore failure falls back and still emits the same bytes.
orig_restore = st.dec.restore


def _boom(_snap):
    raise RuntimeError("forced restore failure")


stats0 = D.prefix_stats()
try:
    st.dec.restore = _boom
    fallback = D.decode_prompts(PROMPTS, max_new=MAX_NEW)
finally:
    st.dec.restore = orig_restore
stats = {k: D.prefix_stats()[k] - stats0[k] for k in stats0}
gate("forced restore failure: same bytes, full-prefill fallback",
     fallback == fresh and stats["fallbacks"] == len(PROMPTS)
     and stats["prefix_prefills"] == 1 + len(PROMPTS), (stats, fallback))

print("\nKV-PREFIX-%s: %d fail(s)" % ("OK" if not fails else "FAILED", fails))
sys.exit(1 if fails else 0)
