"""Vectorised prefill: numpy rolling hash + searchsorted, instead of a Python dict.

The dict version runs at 2.5-3.3 MB/s, so a 1 MiB document costs ~0.4 s and a 100 MiB one would
cost 40 s. This does the same job in numpy and keeps the LAST occurrence, which is what the
dict version does (`table[key] = next` overwrites).
"""
import sys, time
import numpy as np

W = 16
BASE = np.uint64(1000003)


def _hash_windows(arr, width=W):
    """arr: uint8 (n,) -> uint64 rolling hash of every window of `width`."""
    n = arr.shape[0] - width + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(width):
        h = h * BASE + arr[j:j + n].astype(np.uint64)
    return h


def build(arr, width=W):
    """Return (keys_sorted, vals) where vals[i] is the byte after keys_sorted[i], last wins."""
    arr = np.asarray(arr, dtype=np.uint8)
    h = _hash_windows(arr, width)
    # the final window has no following byte, so drop it to match `nxt`
    h = h[:-1]
    nxt = arr[width:]
    # keep the LAST occurrence of each hash
    keys, last = np.unique(h, return_index=False), None
    order = np.argsort(h, kind="stable")
    hs = h[order]
    ns = nxt[order]
    # for equal hashes take the last one in document order
    if hs.size:
        first = np.r_[True, hs[1:] != hs[:-1]]
        last_idx = np.r_[np.nonzero(first)[0][1:] - 1, hs.size - 1]
        keys = hs[last_idx]
        vals = ns[last_idx]
    else:
        keys = hs
        vals = ns
    return keys, vals


def lookup(keys, vals, arr, width=W):
    if keys.size == 0:
        return -1
    h = _hash_windows(np.asarray(arr, dtype=np.uint8)[-width:], width)[0]
    i = int(np.searchsorted(keys, h))
    if i < keys.size and keys[i] == h:
        return int(vals[i])
    return -1


if __name__ == "__main__":
    doc = open("_paper/kjv.txt", "rb").read()[: 1 << 20]
    doc = np.frombuffer(bytes(b if b < 128 else 32 for b in doc), dtype=np.uint8)

    t0 = time.perf_counter(); keys, vals = build(doc); dt = time.perf_counter() - t0
    print("numpy prefill: %.3f s for %.2f MiB (%.1f MB/s), %d keys"
          % (dt, doc.size / 2**20, doc.size / dt / 1e6, keys.size))

    t0 = time.perf_counter()
    d = {}
    for t in range(W - 1, doc.size - 1):
        d[bytes(doc[t - W + 1:t + 1])] = int(doc[t + 1])
    dt2 = time.perf_counter() - t0
    print("dict  prefill: %.3f s (%.1f MB/s), %d keys" % (dt2, doc.size / dt2 / 1e6, len(d)))
    print("speedup: %.0fx" % (dt2 / dt))

    ok = tot = 0
    for s in range(W - 1, doc.size - 1, 997):
        win = bytes(doc[s - W + 1:s + 1])
        if win not in d:
            continue
        tot += 1
        ok += (lookup(keys, vals, doc[:s + 1]) == d[win])
    print("agreement with the dict: %d/%d = %.4f" % (ok, tot, ok / max(1, tot)))
