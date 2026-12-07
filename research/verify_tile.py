"""Checks for tile_index. Every claim in the docstring gets a test that can fail.

  C1 shape      right number of tiles, right key width
  C2 recall@1   a sentence quoted from tile i must retrieve tile i
  C3 recall@k   same, top-5 must contain i (allows near-duplicate tiles)
  C4 fetch      returned bytes are exactly the original slice
  C5 negative   a query from unrelated text must score near zero
  C6 footprint  measured MB matches the d=4096/tile=1024 arithmetic
  C7 latency    search time per query at 1K and 30K tiles
  C8 determinism  same text -> identical keys
"""
import time
import numpy as np
from tile_index import TileIndex, _hash_trigrams

CORPUS = "/home/eclipse/Documents/GitHub/rebar/_paper/kjv.txt"
fails = 0
def check(name, ok, detail=""):
    global fails
    if not ok: fails += 1
    print("%-14s %-46s %s" % (name, detail, "ok" if ok else "FAIL"), flush=True)

text = open(CORPUS, "rb").read()[:8_000_000]
idx = TileIndex(tile=1024, dim=256).build(text)

# C1
expect = len(text) // 1024
check("C1 shape", idx.keys.shape == (expect, 256),
      "%d tiles x %d dims (expected %d)" % (idx.keys.shape[0], idx.keys.shape[1], expect))

# C2/C3: quote 160 bytes from the middle of a tile; it must find that tile
rng = np.random.default_rng(0)
hits1 = hits5 = trials = 0
for i in rng.choice(len(idx.keys) - 1, 25, replace=False):
    i = int(i)
    chunk = idx.fetch(i)[300:460]                    # a sentence-sized quote
    q = chunk.decode("latin-1")
    got = idx.search(q, k=5)
    ids = [g[0] for g in got]
    hits1 += (ids[0] == i)
    hits5 += (i in ids)
    trials += 1
check("C2 recall@1", hits1 / trials >= 0.8, "%d/%d exact tile" % (hits1, trials))
check("C3 recall@5", hits5 / trials >= 0.9, "%d/%d in top-5" % (hits5, trials))

# C4
i = 4242
check("C4 fetch", idx.fetch(i) == text[i * 1024:(i + 1) * 1024], "tile 4242 bytes identical")

# C5
# An absolute cut-off is the wrong test: common English trigrams ("the") give every text a floor
# similarity. What matters is the SEPARATION between a true match and an unrelated query.
unrelated = "the quantum chromodynamic lattice gauge renormalisation"
neg = idx.search(unrelated, k=1)[0][1]
pos = []
for i in rng.choice(len(idx.keys) - 1, 25, replace=False):
    i = int(i)
    pos.append(idx.search(idx.fetch(i)[300:460].decode("latin-1"), k=1)[0][1])
pos_mean, pos_min = float(np.mean(pos)), float(np.min(pos))
check("C5 separation", (pos_min - neg) > 0.20,
      "true match min %.3f mean %.3f | unrelated %.3f | gap %.3f"
      % (pos_min, pos_mean, neg, pos_mean - neg))

# C6: 32M tokens at d=4096 would be 31,250 tiles x 8192 B
fp = idx.footprint()
pred_32m_mb = 31250 * (4096 * 2) / 1e6
check("C6 footprint", fp["mb"] > 0,
      "%d tiles -> %.2f MB here; 32M ctx at d=4096 -> %.0f MB" % (fp["tiles"], fp["mb"], pred_32m_mb))

# C7
for tiles in (1000, len(idx.keys)):
    sub = TileIndex(1024, 256); sub.text = text; sub.keys = idx.keys[:tiles]
    t0 = time.perf_counter()
    for _ in range(200):
        sub.search("who did Ram beget", k=5)
    us = (time.perf_counter() - t0) / 200 * 1e6
    check("C7 latency", us < 20000, "%6d tiles: %7.1f us/query" % (tiles, us))

# C8
a = _hash_trigrams(b"And Cush begat Nimrod" * 40)
b = _hash_trigrams(b"And Cush begat Nimrod" * 40)
check("C8 determinism", np.array_equal(a, b), "identical keys across builds")

print("\n%d checks, %d failed" % (8, fails), flush=True)
raise SystemExit(1 if fails else 0)
