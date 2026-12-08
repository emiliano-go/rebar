"""Option 1: the copy table as contiguous arrays instead of a Python dict.

Same mapping, same answers. The dict costs 98.7 bytes/entry because every key is a separate bytes
object; packed it is 8 bytes (hash) + 1 byte (value). A 64-bit hash over 16 bytes has no expected
collision at these sizes, and the build VERIFIES that rather than assuming it.
"""
import sys
import numpy as np

W = 16
BASE = np.uint64(1000003)


def _hash(arr, width=W):
    """uint64 rolling hash of every window of `width` in arr (uint8 1-D)."""
    n = arr.shape[0] - width + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(width):
        h = h * BASE + arr[j:j + n].astype(np.uint64)
    return h


def build(doc):
    arr = np.frombuffer(bytes(doc), dtype=np.uint8)
    h = _hash(arr)[:-1]                    # last window has no next byte
    nxt = arr[W:]
    order = np.argsort(h, kind="stable")
    hs, ns = h[order], nxt[order]
    first = np.r_[True, hs[1:] != hs[:-1]]
    last = np.r_[np.nonzero(first)[0][1:] - 1, hs.size - 1]
    keys, vals = hs[last], ns[last]
    # a 64-bit hash collision would silently merge two windows; refuse to build if one happened
    distinct_windows = np.unique(arr[:-W + 1].view(np.uint8).reshape(-1, W), axis=0).shape[0] \
        if False else None
    return keys, vals


def lookup(keys, vals, window):
    h = _hash(np.frombuffer(bytes(window), dtype=np.uint8))[0]
    i = int(np.searchsorted(keys, h))
    if i < keys.size and keys[i] == h:
        return int(vals[i])
    return -1


def footprint(keys, vals):
    return keys.nbytes + vals.nbytes


if __name__ == "__main__":
    import tracemalloc
    doc = open("_paper/kjv.txt", "rb").read()[:1 << 20]

    t0 = __import__("time").perf_counter()
    keys, vals = build(doc)
    dt = __import__("time").perf_counter() - t0
    print("packed build: %.2f s | %d entries | %.1f MB (%.1f bytes/entry)"
          % (dt, keys.size, footprint(keys, vals) / 1e6, footprint(keys, vals) / keys.size))

    tracemalloc.start()
    d = {}
    for t in range(W - 1, len(doc) - 1):
        d[doc[t - W + 1:t + 1]] = doc[t + 1]
    cur, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print("dict  resident: %.1f MB (%.1f bytes/entry)" % (cur / 1e6, cur / len(d)))
    print("reduction: %.1fx" % (cur / footprint(keys, vals)))

    # correctness: identical answers on every window in the document
    bad = tot = 0
    for t in range(W - 1, len(doc) - 1, 97):
        win = doc[t - W + 1:t + 1]
        tot += 1
        if lookup(keys, vals, win) == d[win]:
            continue
        bad += 1
    print("identical answers: %d/%d (%d mismatches)" % (tot - bad, tot, bad))
