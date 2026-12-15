"""Long-request training rows for the window-expansion fine-tune.

Wraps existing trace rows (singles + compounds from the intent2 mix)
in polite filler to reach 130-380 byte requests. The filler carries
no intent of its own, so targets stay byte-identical - the model
learns to hold a request across a long prefix/suffix instead of
losing its head when it falls out of a 128-byte window.

Long rows are balanced across target shape (single/compound) and
length band. The first version took whatever rows happened to cross
150 bytes; because singles are short and compounds are long, almost
every long row was a compound (7865/7955 in 121-200B), teaching the
model "long request => compound" and making long-wrapped singles
decode as hallucinated compounds. Quotas here remove that confound.
Wrapper phrasings here are deliberately disjoint from long_eval.py's.

Output: /tmp/reason_long/train.jsonl (intent2 rows + long rows,
shuffled) + val.jsonl copied from reason_intent. Env LONG_SRC and
LONG_OUT override the input/output directories.
"""
import json
import os
import random
import shutil

SRC = os.environ.get("LONG_SRC", "/tmp/reason_intent2/train.jsonl")
OUT = os.environ.get("LONG_OUT", "/tmp/reason_long")
VAL = "/tmp/reason_intent/val.jsonl"
PER_BAND = 1400  # rows per (shape, length band)
BANDS = [(130, 199), (200, 299), (300, 380)]

PREFIX = [
    "when you have a moment, please would you ",
    "quick favour to ask - could you ",
    "hope you are well, and when you can, please ",
    "just a small request: could you ",
    "at some point today, if possible, please ",
    "hello, hope your day is going well - when you get a second, could you kindly ",
    "sorry to trouble you, I just had a small thing to ask: when convenient, would you ",
    "good day, hope all is fine with you; before anything else, please, if you can, ",
]
SUFFIX = [
    " - no hurry at all, whenever suits you best",
    ", thank you so much for taking care of this",
    " whenever you get a chance, I really appreciate it",
    " - thanks again for all your help with this sort of thing",
    ", and thanks a lot in advance for your kind help",
    " - absolutely no rush, just whenever you have a free moment, thank you",
    " if that is alright with you, I appreciate your time and help very much",
]
MID = [
    "",
    " there is no pressure at all, any time today works for me,",
    " thanks in advance, I know you are busy, and I really appreciate it,",
]
PAD = [
    " - thanks so much for your help with this",
    ", I really appreciate your time and patience",
    " - no rush at all on this, thank you kindly",
]


def wrap(text, rng, lo, hi):
    for _ in range(300):
        target = rng.randint(lo, hi)
        t = (rng.choice(PREFIX) + rng.choice(MID) + text
             + rng.choice(SUFFIX))
        while len(t.encode()) < target:
            t += rng.choice(PAD)
        n = len(t.encode())
        if lo <= n <= hi:
            return t
    return None


def shape(target):
    if target == "none":
        return "none"
    return "compound" if "step 1" in target else "single"


def main():
    rng = random.Random(777)
    rows = [json.loads(l) for l in open(SRC)]
    pools = {}
    for r in rows:
        pools.setdefault(shape(r["target"]), []).append(r)
    long_rows = []
    stats = {}
    for kind in ("single", "compound"):
        pool = list(pools.get(kind, []))
        if not pool:
            continue
        for lo, hi in BANDS:
            made = 0
            guard = 0
            while made < PER_BAND and guard < 200000:
                guard += 1
                r = rng.choice(pool)
                t = wrap(r["text"], rng, lo, hi)
                if t is None:
                    continue
                long_rows.append({"text": t, "target": r["target"]})
                made += 1
            stats[(kind, lo, hi)] = made
    mix = rows + long_rows
    rng.shuffle(mix)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for r in mix:
            fh.write(json.dumps(r) + "\n")
    shutil.copy(VAL, os.path.join(OUT, "val.jsonl"))
    lens = sorted(len(r["text"].encode()) for r in long_rows)
    print("long rows: %d (bytes %d..%d) total mix %d -> %s"
          % (len(long_rows), lens[0] if lens else 0,
             lens[-1] if lens else 0, len(mix), OUT),
          flush=True)
    for (kind, lo, hi), n in sorted(stats.items()):
        print("  %-8s %3d-%3d: %d" % (kind, lo, hi, n), flush=True)
    if any(n < PER_BAND for n in stats.values()):
        print("WARNING: some quotas under-filled", flush=True)


if __name__ == "__main__":
    main()
