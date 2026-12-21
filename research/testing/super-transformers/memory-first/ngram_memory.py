"""Hashed byte n-gram tables that live outside the model's weights.

A row is 4 bytes: an 8-bit fingerprint of the context hash, the most frequent
next id, and a capped uint16 count. The fingerprint is what makes a collision
visible instead of silent: a lookup whose fingerprint differs from the stored
one is reported as a miss, never as a wrong prediction.

Writes are batch count updates, not gradient steps: for every context the
strongest (bucket, fingerprint) group wins, and inside it the most frequent
next id. Counts are saturated at `CAP` so repeated boilerplate cannot make one
row immortal (the frequency cap the finding asks for).

The tables are numpy memmaps, so their bytes are file-backed and outside any
checkpoint. Nothing here imports torch.
"""
import os

import numpy as np

MULT = 1000003
SALT = 7919
CAP = 4096
ROW_BYTES = 4          # fp u8, top u8, count u16


def fresh_root(path):
    """A clean table directory.

    Tables are memmaps opened read-write and merged into, so a second run on
    the same directory would add its counts to the first run's - a write from
    one experiment would silently change another's memory. Every experiment
    gets its own root and starts it empty.
    """
    import shutil
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


def _hash(ids, order, n_buckets, bits):
    """(bucket, fingerprint) uint64 arrays for every position of `ids`.

    Same fold as Rebar's engram (oldest byte first, MULT per step, order salt),
    with the bucket taken from the low bits and the fingerprint from the bits
    above them.
    """
    ids = np.asarray(ids, dtype=np.uint64)
    n = len(ids)
    h = np.zeros(n, dtype=np.uint64)
    for offset in reversed(range(order)):
        shifted = np.zeros(n, dtype=np.uint64)
        if offset < n:
            shifted[offset:] = ids[: n - offset]
        h = h * np.uint64(MULT) + shifted
    h = h + np.uint64(order * SALT)
    bucket = h & np.uint64(n_buckets - 1)
    fp = ((h >> np.uint64(bits)) ^ (h >> np.uint64(bits + 8))) & np.uint64(0xFF)
    return bucket, fp


class NgramMemory:
    """One memmapped table per order, orders are context lengths."""

    def __init__(self, orders=(2, 3, 4, 5, 6), bits=20, root=None):
        self.orders = tuple(int(o) for o in orders)
        self.bits = int(bits)
        self.n_buckets = 1 << self.bits
        self.root = root
        if root:
            os.makedirs(root, exist_ok=True)
        self.tables = []
        for o in self.orders:
            path = os.path.join(root, "o%d_b%d.u8" % (o, self.bits)) if root else None
            if path and os.path.exists(path):
                t = np.memmap(path, dtype=np.uint8, mode="r+",
                              shape=(self.n_buckets, ROW_BYTES))
            elif path:
                t = np.memmap(path, dtype=np.uint8, mode="w+",
                              shape=(self.n_buckets, ROW_BYTES))
                t[:] = 0
            else:
                t = np.zeros((self.n_buckets, ROW_BYTES), dtype=np.uint8)
            self.tables.append(t)
        self._fp = [np.asarray(t[:, 0]) for t in self.tables] if not root else None

    # ------------------------------------------------------------------ io
    def bytes(self):
        return self.n_buckets * ROW_BYTES * len(self.orders)

    def disk_bytes(self):
        if not self.root:
            return self.bytes()
        return sum(os.path.getsize(os.path.join(self.root, f))
                   for f in os.listdir(self.root))

    def flush(self):
        for t in self.tables:
            if isinstance(t, np.memmap):
                t.flush()

    # --------------------------------------------------------------- write
    def write(self, ids, weight=1):
        """Merge the n-gram statistics of `ids` into the tables."""
        ids = np.asarray(ids, dtype=np.uint64)
        n = len(ids)
        if n < 2:
            return
        y = ids[1:]
        for oi, order in enumerate(self.orders):
            if n <= order:
                continue
            b, f = _hash(ids, order, self.n_buckets, self.bits)
            b, f = b[: n - 1], f[: n - 1]
            # pack (bucket, fp, next id) so np.unique counts exact triples
            key = (b.astype(np.uint64) << np.uint64(16)) \
                | (f.astype(np.uint64) << np.uint64(8)) | y
            uk, cnt = np.unique(key, return_counts=True)
            cnt = (cnt * int(weight)).clip(0, CAP).astype(np.uint64)
            ub = uk >> np.uint64(16)
            uf = (uk >> np.uint64(8)) & np.uint64(0xFF)
            uy = uk & np.uint64(0xFF)
            # best next id per (bucket, fp): sort by bucket, fp, -count
            order3 = np.lexsort((-cnt, uf, ub))
            ub, uf, uy, cnt = ub[order3], uf[order3], uy[order3], cnt[order3]
            first = np.ones(len(ub), dtype=bool)
            first[1:] = (ub[1:] != ub[:-1]) | (uf[1:] != uf[:-1])
            gb, gf, gy, gc = ub[first], uf[first], uy[first], cnt[first]
            # strongest (bucket, fp) group per bucket
            order2 = np.lexsort((-gc, gb))
            gb, gf, gy, gc = gb[order2], gf[order2], gy[order2], gc[order2]
            first2 = np.ones(len(gb), dtype=bool)
            first2[1:] = gb[1:] != gb[:-1]
            wb, wf, wy, wc = gb[first2], gf[first2], gy[first2], gc[first2]

            t = self.tables[oi]
            rows = np.asarray(t[wb])
            fp0 = rows[:, 0].astype(np.uint64)
            c0 = rows[:, 2].astype(np.uint64) | (rows[:, 3].astype(np.uint64) << 8)
            same = (c0 > 0) & (fp0 == wf)
            new = (c0 == 0) | (wc > c0)
            take = same | new
            merged_c = np.where(same, np.minimum(c0 + wc, CAP), wc)
            merged_y = np.where(same, rows[:, 1].astype(np.uint64), wy)
            out = rows.copy()
            out[take, 0] = wf[take]
            out[take, 1] = merged_y[take]
            out[take, 2] = (merged_c[take] & 0xFF).astype(np.uint8)
            out[take, 3] = (merged_c[take] >> 8).astype(np.uint8)
            t[wb] = out
        self.flush()

    # -------------------------------------------------------------- lookup
    def lookup(self, ids):
        """Per order: (match, top, conf) arrays, one entry per position.

        match is True only when the bucket is occupied AND its fingerprint is
        this context's, so a collision is a miss. conf is log2(1+count)
        normalised by log2(1+CAP), in [0, 1].
        """
        ids = np.asarray(ids, dtype=np.uint64)
        n = len(ids)
        out = []
        for t in self.tables:
            b, f = _hash(ids, self.orders[len(out)], self.n_buckets, self.bits)
            rows = np.asarray(t[b])
            c = rows[:, 2].astype(np.uint32) | (rows[:, 3].astype(np.uint32) << 8)
            match = (c > 0) & (rows[:, 0].astype(np.uint32) == f.astype(np.uint32))
            conf = np.log2(1.0 + c) / np.log2(1.0 + CAP)
            out.append((match, rows[:, 1].astype(np.int64), conf))
        return out

    # --------------------------------------------------------------- stats
    def occupancy(self):
        occ = []
        for t in self.tables:
            rows = np.asarray(t[:: 4096])   # sample every 4096th bucket
            c = rows[:, 2].astype(np.uint32) | (rows[:, 3].astype(np.uint32) << 8)
            occ.append(float((c > 0).mean()))
        return occ

    def stats(self, heldout):
        """Capacity and lookup accuracy on data that was never written."""
        ids = np.asarray(heldout, dtype=np.uint64)
        y = ids[1:]
        rows = self.lookup(ids)
        per = {}
        tot_match = tot_acc = tot_n = 0
        for oi, (match, top, conf) in enumerate(rows):
            m = match[: len(y)]
            acc = m & (top[: len(y)] == y)
            n = len(m)
            per[str(self.orders[oi])] = {
                "positions": int(n),
                "hit_rate": round(float(m.mean()), 6),
                "top1_given_hit": round(float(acc.sum() / max(1, m.sum())), 6),
                "coverage": round(float(acc.mean()), 6),
                "mean_conf_on_hit": round(float(conf[: len(y)][m].mean()), 6)
                if m.any() else 0.0,
            }
            tot_match += int(m.sum())
            tot_acc += int(acc.sum())
            tot_n += n
        return {"bits": self.bits, "orders": list(self.orders),
                "table_bytes": self.bytes(), "per_order": per,
                "hit_rate": round(tot_match / max(1, tot_n), 6),
                "top1_given_hit": round(tot_acc / max(1, tot_match), 6),
                "coverage": round(tot_acc / max(1, tot_n), 6)}
