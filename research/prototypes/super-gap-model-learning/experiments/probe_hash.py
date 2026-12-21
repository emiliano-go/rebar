"""Hash-key collision probe for the hashed n-gram memory.

The Lean file `lean/engram_keys.lean` proves the collision and the int64 bound.
This probe measures how many collisions the actual key function has, and the
fixed-base alternative. CPU only.
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def key(bytes_, base):
    k = 0
    for b in bytes_:
        k = k * base + (b + 1)
    return k


def collisions(order, base, sample=None, seed=0):
    if sample is None:
        seqs = itertools.product(range(256), repeat=order)
        n = 256 ** order
    else:
        import random
        rng = random.Random(seed)
        seqs = ([rng.randrange(256) for _ in range(order)] for _ in range(sample))
        n = sample
    seen = set()
    dup = 0
    for s in seqs:
        k = key(s, base)
        if k in seen:
            dup += 1
        seen.add(k)
    return {"order": order, "base": base, "sequences": n, "distinct_keys": len(seen),
            "collisions": dup, "collision_rate": round(dup / n, 6)}


def main():
    out = []
    out.append(collisions(2, 131))
    out.append(collisions(2, 257))
    out.append(collisions(3, 131, sample=200000))
    out.append(collisions(3, 257, sample=200000))
    out.append(collisions(4, 131, sample=200000))
    out.append(collisions(4, 257, sample=200000))
    # int64 range check
    out.append({"order": 8, "base": 131, "max_key": 256 * (131 ** 8 - 1) // 130,
                "int64_max": 2 ** 63 - 1,
                "fits_int64": 256 * (131 ** 8 - 1) // 130 <= 2 ** 63 - 1})
    out.append({"order": 8, "base": 261, "max_key": 260 * (261 ** 8 - 1) // 260,
                "int64_max": 2 ** 63 - 1,
                "fits_int64": 260 * (261 ** 8 - 1) // 260 <= 2 ** 63 - 1})
    for r in out:
        print(r)
    json.dump(out, open(os.path.join(HERE, "..", "results", "hash_collisions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
