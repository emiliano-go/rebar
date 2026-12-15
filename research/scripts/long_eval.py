"""Long-request decode accuracy by length bucket (window-expansion eval).

Wraps held-out val singles in polite filler (disjoint phrasings from
long_data.py's training wrappers), decodes each with the serving
decoder (unconstrained trace path), and scores exact canonical-tail
matches per length bucket (<=120, 121-200, 201-300, 301-380). Prints
flushed per bucket so a killed run still shows completed buckets.

Usage: REBAR_INTENT_CKPT=<arm> python long_eval.py [per_bucket_n]
Env REBAR_DECODER_MAX_TEXT should cover the longest bucket (window-
trained arms raise their own ceiling to 3/4 of the arm window; to
measure the 128-window baseline past 120B set it explicitly, e.g. 520).
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tool_system"))
import torch  # noqa: F401
import intent_decoder as D

WRAPPERS = [
    ("please could you ", ""),
    ("hey, when you get a chance could you ",
     " thank you very much for your help with this"),
    ("sorry to bother you, but could you ",
     " if that is okay with you, thank you so much"),
    ("i was wondering if you could ",
     " when you get a moment, no rush at all, thanks a lot"),
    ("good morning, hope all is well, could you ",
     " whenever you get a chance today, I appreciate it greatly"),
    ("just a quick one when you have a second, please ",
     " - thank you, really, for handling this for me"),
]
LONG_PREFIX = [
    "hello there, hope you are doing well - when you have a free moment, could you please ",
    "sorry for the interruption, I wanted to ask if you could, whenever it suits you, ",
    "hope your week is going fine; before we get on with the day, please, if you can, ",
]
LONG_SUFFIX = [
    " - thank you very much, I really appreciate your help with this",
    ", and thanks a lot for sorting this out when you get the chance",
    " if that works for you, with many thanks in advance for your time",
]
LONG_MID = [
    " there is absolutely no pressure, any time today is fine,",
    " I know you are busy, so thanks in advance for squeezing this in,",
]
WRAP_PREFIX = [w[0] for w in WRAPPERS] + LONG_PREFIX
WRAP_SUFFIX = [w[1] for w in WRAPPERS] + LONG_SUFFIX
BUCKETS = [("<=120", 0, 120), ("121-200", 121, 200),
           ("201-300", 201, 300), ("301-380", 301, 380)]


def wrap(text, rng, lo, hi):
    for _ in range(300):
        p = rng.choice(WRAP_PREFIX)
        s = rng.choice(WRAP_SUFFIX)
        if rng.random() < 0.35:
            p += rng.choice(LONG_MID)
            p += rng.choice(WRAP_PREFIX)
        if rng.random() < 0.35:
            s = rng.choice(WRAP_SUFFIX) + s
        t = p + text + s
        n = len(t.encode())
        if lo <= n <= hi:
            return t
    return None


def main():
    per_bucket = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    rows = [json.loads(l) for l in open("/tmp/reason_intent/val.jsonl")]
    singles = [r for r in rows
               if "step 1" not in r["target"] and r["target"] != "none"]
    rng = random.Random(42)
    for b, lo, hi in BUCKETS:
        items = []
        pool = list(singles)
        rng.shuffle(pool)
        for r in pool:
            if len(items) >= per_bucket:
                break
            t = wrap(r["text"], rng, lo, hi)
            if t is None:
                continue
            items.append((t, r["target"].rsplit(" >> ", 1)[1].strip()))
        if not items:
            continue
        ok = 0
        for t, exp in items:
            got = D.decode(
                t, constrain=os.environ.get("REBAR_CONSTRAIN_TAIL", "0") == "1")
            ok += got.strip() == exp
        print("bucket %s: %d/%d" % (b, ok, len(items)), flush=True)


if __name__ == "__main__":
    main()
