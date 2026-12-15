"""Single-heavy, long-heavy training mix for the next window-512 arm.

Short rows come from /tmp/reason_intent2/train.jsonl with compounds
downsampled to match the single count (plus the 'none' rows), removing the
~3:1 compound prior. Long rows are generated with long_data.wrap in balanced
quotas across single/compound x three length bands. The long validation rows
are held-out val rows wrapped with the eval-only phrasings from long_eval.py;
the trainer scores only val rows[:100] (CE) and [:30] (exact), so the val set
starts with a stratified head of 15 short + 15 long rows (interleaved) and
the remaining rows are shuffled behind it.

Env: MIX_OUT (default /tmp/reason_long_v3), MIX_PER_BAND (default 2667),
MIX_VAL_PER_BAND (default 20), MIX_SEED (default 779).
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import long_data as LD  # noqa: E402

SRC = "/tmp/reason_intent2/train.jsonl"
VALSRC = os.environ.get("VAL_SRC", "/tmp/reason_intent/val.jsonl")
HN_SRC = os.environ.get("HN_SRC", "")
OUT = os.environ.get("MIX_OUT", "/tmp/reason_long_v3")
PER_BAND = int(os.environ.get("MIX_PER_BAND", "2667"))
VAL_PER_BAND = int(os.environ.get("MIX_VAL_PER_BAND", "20"))
SEED = int(os.environ.get("MIX_SEED", "779"))


def shape(target):
    if target == "none":
        return "none"
    return "compound" if "step 1" in target else "single"


def main():
    rng = random.Random(SEED)
    rows = [json.loads(l) for l in open(SRC)]
    pools = {}
    for r in rows:
        pools.setdefault(shape(r["target"]), []).append(r)

    singles = pools.get("single", [])
    compounds = list(pools.get("compound", []))
    none_rows = pools.get("none", [])
    if not singles:
        raise RuntimeError("long_mix: no single rows in %s" % SRC)
    rng.shuffle(compounds)
    short = singles + compounds[:len(singles)] + none_rows
    stats = {}
    long_rows = []
    for kind in ("single", "compound"):
        pool = pools.get(kind, [])
        if not pool:
            raise RuntimeError("long_mix: no %s rows in %s" % (kind, SRC))
        for lo, hi in LD.BANDS:
            made = 0
            guard = 0
            while made < PER_BAND and guard < 300000:
                guard += 1
                r = rng.choice(pool)
                t = LD.wrap(r["text"], rng, lo, hi)
                if t is None:
                    continue
                long_rows.append({"text": t, "target": r["target"]})
                made += 1
            stats[(kind, lo, hi)] = made

    val_rows = [json.loads(l) for l in open(VALSRC)]
    import long_eval as LE
    vpools = {}
    for r in val_rows:
        vpools.setdefault(shape(r["target"]), []).append(r)
    long_val = []
    for kind in ("single", "compound"):
        pool = vpools.get(kind, [])
        if not pool:
            continue
        for lo, hi in LD.BANDS:
            made = 0
            guard = 0
            while made < VAL_PER_BAND and guard < 100000:
                guard += 1
                r = rng.choice(pool)
                t = LE.wrap(r["text"], rng, lo, hi)
                if t is None:
                    continue
                long_val.append({"text": t, "target": r["target"]})
                made += 1

    hard_rows = []
    if HN_SRC and os.path.exists(HN_SRC):
        with open(HN_SRC) as fh:
            hard_rows = [json.loads(l) for l in fh if l.strip()]
    mix = short + long_rows + hard_rows
    rng.shuffle(mix)
    rng.shuffle(val_rows)
    rng.shuffle(long_val)
    head_n = min(15, len(val_rows), len(long_val))
    val_mix = []
    for i in range(head_n):
        val_mix.extend([val_rows[i], long_val[i]])
    tail = val_rows[head_n:] + long_val[head_n:]
    rng.shuffle(tail)
    val_mix.extend(tail)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for r in mix:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "val.jsonl"), "w") as fh:
        for r in val_mix:
            fh.write(json.dumps(r) + "\n")

    print("short %d (singles %d, compounds %d, none %d)"
          % (len(short), len(singles),
             len(short) - len(singles) - len(none_rows),
             len(none_rows)))
    print("long train %d, hard train %d, total train %d, "
          "val %d (long val %d) -> %s"
          % (len(long_rows), len(hard_rows), len(mix), len(val_mix),
             len(long_val), OUT))
    for (kind, lo, hi), n in sorted(stats.items()):
        print("  %-8s %3d-%3d: %d" % (kind, lo, hi, n))
    if any(n < PER_BAND for n in stats.values()):
        print("WARNING: some long quotas under-filled")


if __name__ == "__main__":
    main()
