"""Ceiling check for a compact 1M copy table: (16-byte window -> next byte).

Memory is the reason a rank-128 table cannot hold 1M entries (9 GB across 8 blocks). A copy
table stores a hash of the window and the single byte that followed it: 9 bytes per entry,
9 MB per million -- three orders of magnitude cheaper, and exact by construction.

This measures the ceiling before wiring anything into the model: with the table built over a
1M document, can a query at the cue reproduce the whole answer byte by byte?
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, ".")
import bench_qa as Q

ap = argparse.ArgumentParser()
ap.add_argument("--total", type=int, default=1 << 20)
ap.add_argument("--facts", type=int, default=100)
ap.add_argument("--digits", type=int, default=6)
ap.add_argument("--width", type=int, default=16)
ap.add_argument("--recent", type=int, default=64,
                help="how many trailing bytes of context to skip when a window is ambiguous")
a = ap.parse_args()

doc, planted = Q.document(a.total, a.facts, 1, digits=a.digits)
print("document %d bytes, %d facts, %d-digit answers" % (len(doc), len(planted), a.digits))

# build: window hash -> most recent following byte
table = {}
for t in range(a.width, len(doc) - 1):
    key = doc[t - a.width + 1: t + 1]
    table[key] = doc[t + 1]
print("table entries (distinct windows): %d" % len(table))

ok = 0
for p in planted:
    cue = p["prefix"]
    ans = p["code"]
    got = bytearray()
    ctx = bytearray(cue)
    for _ in range(a.digits):
        key = bytes(ctx[-a.width:])
        if key not in table:
            break
        b = table[key]
        got.append(b)
        ctx.append(b)
    if bytes(got) == ans:
        ok += 1
print("exact copy from a %d-byte window: %d/%d = %.3f"
      % (a.width, ok, len(planted), ok / len(planted)))
