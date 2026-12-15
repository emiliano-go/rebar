"""Single-heavy, long-heavy training mix for the next window-512 arm.

Short rows come from /tmp/reason_intent2/train.jsonl with compounds
downsampled to match the single count (plus the 'none' rows), removing the
~3:1 compound prior. Long rows are generated with long_data.wrap in balanced
quotas across single/compound x three length bands. The long validation rows
are wrapped held-out val rows so training logs show long-request accuracy,
not just short-val exact.

Env: MIX_OUT (default /tmp/reason_long_v3), MIX_PER_BAND (default 2667),
MIX_VAL_PER_BAND (default 20), MIX_SEED (default 779).
"""
import json
import os
import random
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import long_data as LD  # noqa: E402

SRC = "/tmp/reason_intent2/train.jsonl"
VALSRC = "/tmp/reason_intent/val.jsonl"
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
    rng.shuffle(compounds)
    short = singles + compounds[:len(singles)] + pools.get("none", [])
    stats = {}
    long_rows = []
    for kind in ("single", "compound"):
        pool = pools.get(kind, [])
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
                t = LD.wrap(r["text"], rng, lo, hi)
                if t is None:
                    continue
                long_val.append({"text": t, "target": r["target"]})
                made += 1

    mix = short + long_rows
    rng.shuffle(mix)
    val_mix = val_rows + long_val
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for r in mix:
            fh.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "val.jsonl"), "w") as fh:
        for r in val_mix:
            fh.write(json.dumps(r) + "\n")

    print("short %d (singles %d, compounds %d, none %d)"
          % (len(short), len(singles),
             len(short) - len(singles) - len(pools.get("none", [])),
             len(pools.get("none", []))))
    print("long train %d, total train %d, val %d (long val %d) -> %s"
          % (len(long_rows), len(mix), len(val_mix), len(long_val), OUT))
    for (kind, lo, hi), n in sorted(stats.items()):
        print("  %-8s %3d-%3d: %d" % (kind, lo, hi, n))
    if any(n < PER_BAND for n in stats.values()):
        print("WARNING: some long quotas under-filled")


if __name__ == "__main__":
    main()
