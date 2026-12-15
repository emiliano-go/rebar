"""Build a leak-filtered validation set v4 outside the training mix.

Why: the original 600-row val was a random row slice; 13 exact matches and
61 normalized near-duplicates also appear in /tmp/reason_intent2/train.jsonl.
This script removes leaked val rows (exact or normalized text present in
train), dedupes, wraps clean singles/compounds into the three long bands with
the eval-only wrappers from long_eval.py, and writes a val.jsonl whose first
30 rows are a stratified head of 15 short + 15 long rows (so the trainer's
va_rows[:30] exact and [:100] CE slices include long requests).

It is additive: the original val and train files are never modified.

Outputs in OUT:
  val_clean.jsonl   leak-filtered deduped natural rows
  val_long.jsonl    wrapped long rows (eval wrappers)
  val.jsonl         stratified head + shuffled tail
  report.json       counts, leaks removed, source hashes, timestamp

Usage:
  python research/scripts/val_v4.py [OUT]
Env: VAL_TRAIN, VAL_SRC, VAL_SEED, VAL_PER_BAND.
"""
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

TRAIN = os.environ.get("VAL_TRAIN", "/tmp/reason_intent2/train.jsonl")
SRC = os.environ.get("VAL_SRC", "/tmp/reason_intent/val.jsonl")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/reason_val_v4"
SEED = int(os.environ.get("VAL_SEED", "20261215"))
PER_BAND = int(os.environ.get("VAL_PER_BAND", "20"))
BANDS = [(130, 199), (200, 299), (300, 380)]


def norm(text):
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def shape(target):
    if target == "none":
        return "none"
    return "compound" if "step 1" in target else "single"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    import long_eval as LE

    train_exact, train_norm = set(), set()
    with open(TRAIN) as fh:
        for line in fh:
            text = json.loads(line)["text"]
            train_exact.add(text)
            train_norm.add(norm(text))
    with open(SRC) as fh:
        rows = [json.loads(l) for l in fh]

    clean = []
    seen = set()
    leaked_exact = leaked_norm = dup = 0
    for r in rows:
        t = norm(r["text"])
        if t in seen:
            dup += 1
            continue
        if r["text"] in train_exact:
            leaked_exact += 1
            continue
        if t in train_norm:
            leaked_norm += 1
            continue
        seen.add(t)
        clean.append(r)

    rng = random.Random(SEED)
    long_rows = []
    vpools = {}
    for r in clean:
        vpools.setdefault(shape(r["target"]), []).append(r)
    for kind in ("single", "compound"):
        pool = vpools.get(kind, [])
        if not pool:
            continue
        for lo, hi in BANDS:
            made = 0
            guard = 0
            while made < PER_BAND and guard < 100000:
                guard += 1
                r = rng.choice(pool)
                t = LE.wrap(r["text"], rng, lo, hi)
                if t is None:
                    continue
                long_rows.append({"text": t, "target": r["target"]})
                made += 1

    rng.shuffle(clean)
    rng.shuffle(long_rows)
    head_n = min(15, len(clean), len(long_rows))
    val_mix = []
    for i in range(head_n):
        val_mix.extend([clean[i], long_rows[i]])
    tail = clean[head_n:] + long_rows[head_n:]
    rng.shuffle(tail)
    val_mix.extend(tail)

    os.makedirs(OUT, exist_ok=True)
    for name, data in (("val_clean.jsonl", clean),
                       ("val_long.jsonl", long_rows),
                       ("val.jsonl", val_mix)):
        with open(os.path.join(OUT, name), "w") as fh:
            for r in data:
                fh.write(json.dumps(r) + "\n")
    report = {
        "tool": "val_v4",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sources": {"train": TRAIN, "val": SRC},
        "sha256": {"train": _sha(TRAIN), "val": _sha(SRC)},
        "seed": SEED,
        "input_rows": len(rows),
        "clean_rows": len(clean),
        "long_rows": len(long_rows),
        "val_head": {"short": head_n, "long": head_n, "total": 2 * head_n},
        "val_total": len(val_mix),
        "removed": {"duplicate_in_val": dup,
                    "exact_leak_into_train": leaked_exact,
                    "normalized_leak_into_train": leaked_norm},
        "long_per_band": PER_BAND,
        "note": "Additive clean val; training mix such as long_mix.py may "
                "still contain leaked rows unless regenerated.",
    }
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
