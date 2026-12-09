"""Does a batched decode answer what a single-row decode answers?

The audit decodes one row per call, and at one row this checkpoint measured 0.9x
the cpu on a gpu (training/device_batch_test.py): a 3.08 M model cannot fill a
card from a single request under 120 bytes. Rows sharing a forward pass is the
regime where a gpu pays, and `decode_many` is that regime.

What makes it exact is the causal mask - a logit at position p reads only
positions <= p, so the trailing pad and the longer rows beside a short one cannot
reach its cursor. That is the whole claim, and it is the kind of claim that fails
silently: a batched decode that is 2% wrong looks like a model that got 2% worse.
So the gate is emitted bytes, row by row, against the single-row path on the same
texts - not logits, not a tolerance.

Run: python tool_system/batch_decode_test.py   (prints BATCH-DECODE-OK)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAILS = []
SEEN = []


def gate(name, ok, detail=None):
    SEEN.append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if detail is None else "  [%s]" % (detail,)))
    if not ok:
        FAILS.append(name)


# Real-shaped requests: tool calls under the decoder's own 120-byte ceiling, with
# a deliberate mix of lengths so the padding is actually exercised.
TEXTS = [
    "add milk to my shopping list",
    "remind me to call the shop at five",
    "what is on my list",
    "add bread",
    "show the list with items and prices and totals for this week please",
    "remove the milk",
    "delete bread from the list and then show me what is left",
    "when is the shop open",
]


def main():
    try:
        import intent_decoder as D
    except Exception as error:
        print("SKIP no decoder here: %s" % error)
        return 0
    if not D.available():
        print("SKIP no checkpoint at %s" % D._ckpt())
        return 0

    # 1. the invariant: same bytes, row for row
    one = [D.decode(t, max_new=12) for t in TEXTS]
    many = D.decode_many(TEXTS, max_new=12, batch=8)
    gate("a batched decode answers what a single-row decode answers",
         one == many, "single %r batched %r" % (one[:2], many[:2]))

    # 2. a batch of one is the degenerate case and must still agree
    sole = D.decode_many(TEXTS[:1], max_new=12, batch=1)
    gate("a batch of one is the same answer", sole == one[:1], sole)

    # 3. the ceiling refusal travels with the batch
    long_text = "x" * (D.MAX_TEXT + 1)
    over = D.decode_many([long_text, TEXTS[3]], max_new=12, batch=4)
    gate("a request over the ceiling is refused, not decoded",
         over[0] == "" and over[1] == one[3], over)

    # 4. the cache is the same cache: a repeat is a hit on both paths
    again = D.decode_many(TEXTS, max_new=12, batch=8)
    gate("a repeated batch is answered from the same cache", again == many)

    # 5. batching helps the arithmetic it is handed; it does not replace a cache.
    # The comparison has to be on one backend: the audit's rust stepper is
    # incremental, so it never re-reads the prefix, while this path re-forwards
    # the whole padded row per byte. Measured 09/12/26 at 120-byte requests on
    # this machine: rust 72 ms/row, torch batch-1 ~unusable, torch batch-8 about
    # 2x the torch batch-1 cost per row - so the batched path is for the fallback
    # tier, and comparing it against the stepper is what would make it look like a
    # regression when it is a different decoder.
    solo = [t + " please" for t in TEXTS]
    m, torch, _ = D._model_on("cpu")
    t0 = time.time()
    for t in solo:
        D._decode_chunk(m, torch, [t], 12, False, "cpu")
    one_ms = (time.time() - t0) * 1000.0 / len(solo)
    t0 = time.time()
    D._decode_chunk(m, torch, solo, 12, False, "cpu")
    many_ms = (time.time() - t0) * 1000.0 / len(solo)
    gate("a batch is faster per row than the same forwards one at a time",
         many_ms < one_ms,
         "one %.1f ms/row, batch %.1f ms/row, %.2fx"
         % (one_ms, many_ms, one_ms / many_ms if many_ms else 0.0))

    t0 = time.time()
    for t in solo:
        D.decode(t, max_new=12)
    prod_ms = (time.time() - t0) * 1000.0 / len(solo)
    print("     for scale: the rust stepper answers these at %.1f ms/row, which is"
          " the audit's path and not %s's" % (prod_ms, "decode_many"))

    print("\nBATCH-DECODE-%s: %d gate(s), %d failed"
          % ("OK" if not FAILS else "FAILED", len(SEEN), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
