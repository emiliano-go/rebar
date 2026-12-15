"""Answers the second external review's biggest worry: the 7.67x copy-table overhead.

The table stores a 64-bit hash (8 B) + next byte (1 B) per distinct 16-byte window. Hash width is
the only real compression dial: truncating makes distinct windows share a key, and the build's
keep-last policy then silently returns the wrong next byte for the merged ones. This sweep measures
exactly that trade-off per width - "compress it" is only actionable if we know how many answers
change. The 64-bit table's answers are the reference (verified identical to a dict earlier).

Keeping the HIGH bits preserves sort order, so searchsorted still works unchanged.
An FM-index over the source (~1.5-2x total) is the roadmap target; this measurement bridges today's
7.67x toward it.
"""
import numpy as np
from packed_table import build, W, _hash

doc = open("_paper/kjv.txt", "rb").read()[:1 << 20]
keys64, vals = build(doc)
arr = np.frombuffer(doc, dtype=np.uint8)
src_mb = arr.size / 1e6

# query set: every 13th window of the document - all are table hits by construction
s = np.arange(0, arr.size - W, 13, dtype=np.int64)
hq64 = _hash(arr)[s]              # hash of the window starting at s

i = np.searchsorted(keys64, hq64)
assert (keys64[i] == hq64).all(), "reference lookup must hit every window"
ans_ref = vals[i]

def trunc_table(w):
    """Keep the top w bits, keep-last dedup (same ambiguity policy as build)."""
    if w == 64:
        return keys64, vals
    kw = keys64 >> np.uint64(64 - w)
    last = np.r_[kw[1:] != kw[:-1], True]
    return kw[last].copy(), vals[last].copy()

def answers(k, v, w):
    hq = hq64 if w == 64 else (hq64 >> np.uint64(64 - w))
    i = np.searchsorted(k, hq)
    i = np.clip(i, 0, k.size - 1)
    hit = k[i] == hq
    out = np.full(s.size, 255, dtype=np.uint8)
    out[hit] = v[i[hit]]
    return out

print("%-6s %-9s %-12s %-9s %-10s %s" % ("bits", "entries", "B/entry", "MB/1MiB", "x source", "wrong answers"))
best = None
for w in (64, 48, 40, 32, 28, 24, 20, 16):
    k, v = trunc_table(w)
    a = answers(k, v, w)
    mism = int((a != ans_ref).sum())
    bpe = w / 8 + 1
    mb = k.size * bpe / 1e6
    print("%-6d %-9d %-12.1f %-9.2f %-10.2f %d/%d = %.3f%%"
          % (w, k.size, bpe, mb, mb / src_mb, mism, s.size, 100 * mism / s.size), flush=True)
    if w != 64 and mism / s.size < 0.001 and best is None:
        best = (w, mb, mb / src_mb)
print()
if best:
    print("RECOMMEND: %d-bit keys -> %.2f MB per MiB = %.2fx source (from 7.67x, %.0f%% smaller),"
          " answer mismatch < 0.1%%" % (best[0], best[1], best[2], 100 * (1 - best[2] / 7.67)))
print("ROADMAP TARGET: FM-index/BWT over the source ~ 1.5-2.0x total (bigger implementation)")
print("SWEEP-DONE")

# ---- phase 2: why truncation failed, and the fix ----
# The raw rolling hash has STRUCTURED high bits (shared text prefixes => correlated polynomial terms),
# so truncation collides ~180x more than the random model predicts. A splitmix64 finalizer avalanches
# the bits; if the random model then holds, mismatch(n bits) ~= entries / 2^n.
M1 = np.uint64(0xbf58476d1ce4e5b9)
M2 = np.uint64(0x94d049bb133111eb)
S1 = np.uint64(30)
S2 = np.uint64(27)
S3 = np.uint64(31)
def mix(h):
    h = h ^ (h >> S1)
    h = h * M1
    h = h ^ (h >> S2)
    h = h * M2
    return h ^ (h >> S3)

print("\n--- with splitmix64 bit-mixer before truncation ---")
mk = mix(keys64.copy())
mq = mix(hq64.copy())
order = np.argsort(mk, kind="stable")
mks, mvs = mk[order], vals[order]
last = np.r_[mks[1:] != mks[:-1], True]
keys_m, vals_m = mks[last], mvs[last]          # 64-bit mixed table (dedup identical)
print("mixed 64-bit entries: %d (raw was %d)" % (keys_m.size, keys64.size))
for w in (48, 40, 32, 28, 24):
    kw = keys_m >> np.uint64(64 - w)
    lastw = np.r_[kw[1:] != kw[:-1], True]
    k2, v2 = kw[lastw].copy(), vals_m[lastw].copy()
    hq = mq >> np.uint64(64 - w)
    i = np.searchsorted(k2, hq)
    i = np.clip(i, 0, k2.size - 1)
    hit = k2[i] == hq
    out = np.full(s.size, 255, dtype=np.uint8)
    out[hit] = v2[i[hit]]
    mism = int((out != ans_ref).sum())
    bpe = w / 8 + 1
    mb = k2.size * bpe / 1e6
    print("%-6d entries %-8d B/entry %-4.1f MB/1MiB %-5.2f x source %-4.2f wrong %d/%d = %.4f%%"
          % (w, k2.size, bpe, mb, mb / src_mb, mism, s.size, 100 * mism / s.size), flush=True)
print("MIXED-SWEEP-DONE")
