"""Long-request decode accuracy by length bucket (window-expansion eval).

Wraps held-out val singles in polite filler (disjoint phrasings from
long_data.py's training wrappers), decodes each with the serving
decoder (unconstrained trace path), and scores exact canonical-tail
matches per length bucket. Prints flushed per bucket so a killed run
still shows completed buckets.

Usage: REBAR_INTENT_CKPT=<arm> python long_eval.py [per_bucket_n]
Env REBAR_DECODER_MAX_TEXT should cover the longest bucket (the
decoder auto-raises its ceiling for window-trained arms at load).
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


def main():
    per_bucket = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    rows = [json.loads(l) for l in open("/tmp/reason_intent/val.jsonl")]
    singles = [r for r in rows
               if "step 1" not in r["target"] and r["target"] != "none"]
    rng = random.Random(42)
    buckets = {}
    for r in singles:
        w = rng.choice(WRAPPERS)
        t = w[0] + r["text"] + w[1]
        n = len(t.encode())
        b = ("<=120" if n <= 120 else "121-200" if n <= 200
             else "201-300" if n <= 300 else "301+")
        buckets.setdefault(b, []).append(
            (t, r["target"].rsplit(" >> ", 1)[1].strip()))
    for b in ("<=120", "121-200", "201-300", "301+"):
        items = buckets.get(b, [])[:per_bucket]
        if not items:
            continue
        ok = 0
        for t, exp in items:
            got = D.decode(t, constrain=False)
            ok += got.strip() == exp
        print("bucket %s: %d/%d" % (b, ok, len(items)), flush=True)


if __name__ == "__main__":
    main()
