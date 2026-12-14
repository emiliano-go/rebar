"""Long-request training rows for the window-expansion fine-tune.

Wraps existing trace rows (singles + compounds from the intent2 mix)
in polite filler to reach 150-480 byte requests. The filler carries
no intent of its own, so targets stay byte-identical - the model
learns to hold a request across a long prefix/suffix instead of
losing its head when it falls out of a 128-byte window. Wrapper
phrasings here are deliberately disjoint from the baseline eval's.

Output: /tmp/reason_long/train.jsonl (intent2 rows + long rows,
shuffled) + val.jsonl copied from reason_intent.
"""
import json
import os
import random
import shutil

SRC = "/tmp/reason_intent2/train.jsonl"
OUT = "/tmp/reason_long"

PREFIX = [
    "when you have a moment, please would you ",
    "quick favour to ask - could you ",
    "hope you are well, and when you can, please ",
    "just a small request: could you ",
    "at some point today, if possible, please ",
]
SUFFIX = [
    " - no hurry at all, whenever suits you best",
    ", thank you so much for taking care of this",
    " whenever you get a chance, I really appreciate it",
    " - thanks again for all your help with this sort of thing",
]


def main():
    rng = random.Random(777)
    rows = [json.loads(l) for l in open(SRC)]
    long_rows = []
    pool = list(rows)
    rng.shuffle(pool)
    for r in pool:
        if len(long_rows) >= 8000:
            break
        t = rng.choice(PREFIX) + r["text"] + rng.choice(SUFFIX)
        n = len(t.encode())
        if not (150 <= n <= 480):
            continue
        long_rows.append({"text": t, "target": r["target"]})
    mix = rows + long_rows
    rng.shuffle(mix)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for r in mix:
            fh.write(json.dumps(r) + "\n")
    shutil.copy("/tmp/reason_intent/val.jsonl",
                os.path.join(OUT, "val.jsonl"))
    lens = sorted(len(r["text"].encode()) for r in long_rows)
    print("long rows: %d (bytes %d..%d) total mix %d -> %s"
          % (len(long_rows), lens[0], lens[-1], len(mix), OUT),
          flush=True)


if __name__ == "__main__":
    main()
