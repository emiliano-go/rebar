"""What does the state actually cost, measured rather than assumed."""
import sys, sys as _s, tracemalloc
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import numpy as np

W = 16
doc = np.frombuffer(open("_paper/kjv.txt", "rb").read()[: 1 << 20], dtype=np.uint8)

# copy table: 16-byte key -> 1 byte value
tracemalloc.start()
tbl = {}
for t in range(W - 1, len(doc) - 1):
    tbl[bytes(doc[t - W + 1:t + 1])] = int(doc[t + 1])
cur, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print("copy table @1MiB: %d entries | %.1f MB resident" % (len(tbl), cur / 1e6))
print("  bytes/entry: %.1f" % (cur / len(tbl)))

# what a rank-R per-byte key table would cost (the design that was rejected)
for R in (16, 128):
    per = 9  # bytes per (position, block, rank) measured earlier
    gb = 1e6 * 8 * R * per / 1e9
    print("rank-%-3d per-byte table, 8 blocks @1M: %.1f GB" % (R, gb))

# the live matrix state of FastWeightMemory is context-independent
rank, d, heads = 16, 128, 4
floats = heads * rank * (d // heads)
print("matrix state per block: %d floats = %.1f KB (fp32), does NOT grow with context"
      % (floats, floats * 4 / 1024))
print("matrix state, 8 blocks: %.1f KB" % (8 * floats * 4 / 1024))
