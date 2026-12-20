#!/usr/bin/env python3
"""IIMT - Interval-Indexed Memory with Taint (Python semantics prototype).

Implements the mechanism of
research/findings/2026-12/super-memory/09-interval-indexed-memory-taint.md:

  * a deterministic interval stabbing treap keyed by low endpoint with a
    max-high augmentation (one index per clock),
  * memory records with event / ingest clocks, aspect, authority and taint
    intervals,
  * adjudication of overlapping versions (authority, then ingest, then seq),
  * taint propagation over the provenance DAG with intersection at query time,
  * current / history / duration / count_changes queries.

Stdlib only, CPU only, deterministic (splitmix64 priorities, fixed seeds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

INF = math.inf
MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """Deterministic 64-bit mixer used for treap priorities."""
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


@dataclass(frozen=True)
class Interval:
    """Half-open interval [lo, hi); hi may be +inf."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (self.lo <= self.hi):
            raise ValueError("interval lo must be <= hi: %r" % (self,))

    def contains(self, t: float) -> bool:
        return self.lo <= t < self.hi

    def overlaps(self, a: float, b: float) -> bool:
        return self.lo < b and self.hi > a

    def clip(self, a: float, b: float) -> Optional["Interval"]:
        lo, hi = max(self.lo, a), min(self.hi, b)
        return Interval(lo, hi) if lo < hi else None

    def length(self, a: float = -INF, b: float = INF) -> float:
        c = self.clip(a, b)
        return 0.0 if c is None else c.hi - c.lo


def merge_intervals(ivs: Iterable[Interval]) -> List[Interval]:
    """Sort and merge overlapping/adjacent intervals."""
    out: List[Interval] = []
    for iv in sorted(ivs, key=lambda z: (z.lo, z.hi)):
        if out and iv.lo <= out[-1].hi:
            if iv.hi > out[-1].hi:
                out[-1] = Interval(out[-1].lo, iv.hi)
        else:
            out.append(iv)
    return out


def intervals_contain(ivs: Sequence[Interval], t: float) -> bool:
    for iv in ivs:
        if t < iv.lo:
            return False
        if t < iv.hi:
            return True
    return False


class IntervalTreap:
    """Array-backed stabbing treap over half-open intervals.

    Nodes are keyed by (lo, seq) with a max-high augmentation.  Priorities are
    splitmix64(seq) so the shape is deterministic for a given insert order and
    independent of the interval endpoints.
    """

    __slots__ = ("lo", "hi", "seq", "prio", "left", "right", "maxhi", "root", "visits")

    def __init__(self) -> None:
        self.lo: List[float] = []
        self.hi: List[float] = []
        self.seq: List[int] = []
        self.prio: List[int] = []
        self.left: List[int] = []
        self.right: List[int] = []
        self.maxhi: List[float] = []
        self.root: int = -1
        self.visits: int = 0

    def __len__(self) -> int:
        return len(self.lo)

    # -- structure -------------------------------------------------------
    def _update(self, n: int) -> None:
        m = self.hi[n]
        l, r = self.left[n], self.right[n]
        if l != -1 and self.maxhi[l] > m:
            m = self.maxhi[l]
        if r != -1 and self.maxhi[r] > m:
            m = self.maxhi[r]
        self.maxhi[n] = m

    def _rotate_right(self, n: int) -> int:
        l = self.left[n]
        self.left[n] = self.right[l]
        self.right[l] = n
        self._update(n)
        self._update(l)
        return l

    def _rotate_left(self, n: int) -> int:
        r = self.right[n]
        self.right[n] = self.left[r]
        self.left[r] = n
        self._update(n)
        self._update(r)
        return r

    def _insert(self, node: int, idx: int) -> int:
        if node == -1:
            return idx
        a = (self.lo[idx], self.seq[idx])
        b = (self.lo[node], self.seq[node])
        if a < b:
            self.left[node] = self._insert(self.left[node], idx)
            if self.prio[self.left[node]] < self.prio[node]:
                node = self._rotate_right(node)
        else:
            self.right[node] = self._insert(self.right[node], idx)
            if self.prio[self.right[node]] < self.prio[node]:
                node = self._rotate_left(node)
        self._update(node)
        return node

    def insert(self, lo: float, hi: float, seq: int) -> int:
        idx = len(self.lo)
        self.lo.append(lo)
        self.hi.append(hi)
        self.seq.append(seq)
        self.prio.append(splitmix64(seq + 0x51ED270B))
        self.left.append(-1)
        self.right.append(-1)
        self.maxhi.append(hi)
        self.root = self._insert(self.root, idx)
        return idx

    # -- queries ---------------------------------------------------------
    def stab(self, t: float) -> List[int]:
        """Return treap node ids whose interval contains t (O(log n + k))."""
        out: List[int] = []
        stack = [self.root]
        lo, hi, left, right, maxhi = self.lo, self.hi, self.left, self.right, self.maxhi
        while stack:
            n = stack.pop()
            if n == -1:
                continue
            self.visits += 1
            if lo[n] <= t:
                if left[n] != -1 and maxhi[left[n]] > t:
                    stack.append(left[n])
                if t < hi[n]:
                    out.append(n)
                if right[n] != -1 and maxhi[right[n]] > t:
                    stack.append(right[n])
            else:
                if left[n] != -1 and maxhi[left[n]] > t:
                    stack.append(left[n])
        out.sort()
        return out

    def range_stab(self, a: float, b: float) -> List[int]:
        """Return node ids whose interval overlaps [a, b)."""
        out: List[int] = []
        stack = [self.root]
        lo, hi, left, right, maxhi = self.lo, self.hi, self.left, self.right, self.maxhi
        while stack:
            n = stack.pop()
            if n == -1:
                continue
            self.visits += 1
            if lo[n] < b:
                if left[n] != -1 and maxhi[left[n]] > a:
                    stack.append(left[n])
                if hi[n] > a:
                    out.append(n)
                if right[n] != -1 and maxhi[right[n]] > a:
                    stack.append(right[n])
            else:
                if left[n] != -1 and maxhi[left[n]] > a:
                    stack.append(left[n])
        out.sort()
        return out

    def max_hi(self) -> float:
        return -INF if self.root == -1 else self.maxhi[self.root]

    def check_invariants(self) -> None:
        def walk(n: int, lo_bound, hi_bound) -> float:
            if n == -1:
                return -INF
            key = (self.lo[n], self.seq[n])
            if (lo_bound is not None and key < lo_bound) or (hi_bound is not None and key >= hi_bound):
                raise AssertionError("BST order violated at %d" % n)
            lmax = walk(self.left[n], lo_bound, key)
            rmax = walk(self.right[n], key, hi_bound)
            if self.left[n] != -1 and self.prio[self.left[n]] < self.prio[n]:
                raise AssertionError("heap property violated (left) at %d" % n)
            if self.right[n] != -1 and self.prio[self.right[n]] < self.prio[n]:
                raise AssertionError("heap property violated (right) at %d" % n)
            expect = max(self.hi[n], lmax, rmax)
            if self.maxhi[n] != expect:
                raise AssertionError("maxhi wrong at %d: %r != %r" % (n, self.maxhi[n], expect))
            return expect

        walk(self.root, None, None)


# ---------------------------------------------------------------------------
# Memory records
# ---------------------------------------------------------------------------

STANDING, ONGOING, COMPLETED = "standing", "ongoing", "completed"


@dataclass
class MemoryRecord:
    rid: str
    entity: str
    attribute: str
    value: str
    payload: str
    event_iv: Interval
    ingest_iv: Interval
    aspect: str = STANDING
    authority: int = 0
    principal: str = "user"
    source: str = "user"
    parent: Optional[int] = None  # record seq, provenance DAG edge
    taint_ivs: List[Interval] = field(default_factory=list)
    seq: int = -1

    def effective_event_iv(self) -> Interval:
        """Aspect-aware event interval: open aspects never close silently."""
        if self.aspect in (STANDING, ONGOING) and self.event_iv.hi == INF:
            return self.event_iv
        return self.event_iv


@dataclass
class Resolution:
    entity: str
    attribute: str
    winner: int
    losers: List[int]
    reason: str
    at: float


class MemoryIndex:
    """Three-clock interval index with taint intersection and adjudication."""

    def __init__(self) -> None:
        self.records: List[MemoryRecord] = []
        self.event = IntervalTreap()
        self.ingest = IntervalTreap()
        self.taint = IntervalTreap()  # one node per taint interval
        self.children: Dict[int, List[int]] = {}
        self.resolutions: List[Resolution] = []
        self.taint_work = 0

    # -- construction ----------------------------------------------------
    def add(self, rec: MemoryRecord) -> int:
        rec.seq = len(self.records)
        self.records.append(rec)
        if rec.parent is not None:
            self.children.setdefault(rec.parent, []).append(rec.seq)
        ev = rec.effective_event_iv()
        self.event.insert(ev.lo, ev.hi, rec.seq)
        self.ingest.insert(rec.ingest_iv.lo, rec.ingest_iv.hi, rec.seq)
        for iv in merge_intervals(rec.taint_ivs):
            self.taint.insert(iv.lo, iv.hi, rec.seq)
        return rec.seq

    def close_superseded(self) -> None:
        """Close each version's ingest interval at the first better version.

        A version is superseded by another version of the same lineage that
        outranks it under the adjudication order (authority, ingest start,
        seq).  The index is rebuilt in place; call once after loading.
        """
        by_lineage: Dict[Tuple[str, str], List[int]] = {}
        for r in self.records:
            by_lineage.setdefault((r.entity, r.attribute), []).append(r.seq)
        for seqs in by_lineage.values():
            ranked = sorted(seqs, key=lambda s: (
                self.records[s].authority,
                self.records[s].ingest_iv.lo,
                self.records[s].seq,
            ), reverse=True)
            for pos, s in enumerate(ranked):
                best_later = INF
                for u in ranked[:pos]:
                    if self.records[u].ingest_iv.lo > self.records[s].ingest_iv.lo:
                        best_later = min(best_later, self.records[u].ingest_iv.lo)
                if best_later < self.records[s].ingest_iv.hi:
                    r = self.records[s]
                    self.records[s] = MemoryRecord(
                        rid=r.rid, entity=r.entity, attribute=r.attribute, value=r.value,
                        payload=r.payload, event_iv=r.event_iv,
                        ingest_iv=Interval(r.ingest_iv.lo, best_later), aspect=r.aspect,
                        authority=r.authority, principal=r.principal, source=r.source,
                        parent=r.parent, taint_ivs=r.taint_ivs, seq=r.seq)
        self.event = IntervalTreap()
        self.ingest = IntervalTreap()
        self.taint = IntervalTreap()
        for r in self.records:
            ev = r.effective_event_iv()
            self.event.insert(ev.lo, ev.hi, r.seq)
            self.ingest.insert(r.ingest_iv.lo, r.ingest_iv.hi, r.seq)
            for iv in merge_intervals(r.taint_ivs):
                self.taint.insert(iv.lo, iv.hi, r.seq)

    # -- taint -----------------------------------------------------------
    def revoke(self, seq: int, at: float) -> int:
        """Taint seq and all descendants from `at` on; returns work done."""
        work = 0
        stack = [seq]
        while stack:
            s = stack.pop()
            r = self.records[s]
            if intervals_contain(r.taint_ivs, at):
                continue  # already tainted from at (monotone): prune subtree
            work += 1
            r.taint_ivs = merge_intervals(list(r.taint_ivs) + [Interval(at, INF)])
            self.taint.insert(at, INF, s)
            stack.extend(self.children.get(s, ()))
        self.taint_work += work
        return work

    def tainted_at(self, t: float) -> List[int]:
        return [self.taint.seq[n] for n in self.taint.stab(t)]

    # -- adjudication ----------------------------------------------------
    def adjudicate(self, seqs: Sequence[int], at: float) -> List[Resolution]:
        groups: Dict[Tuple[str, str], List[int]] = {}
        for s in seqs:
            r = self.records[s]
            groups.setdefault((r.entity, r.attribute), []).append(s)
        out: List[Resolution] = []
        for (entity, attribute), group in sorted(groups.items()):
            ranked = sorted(group, key=lambda s: (
                self.records[s].authority,
                self.records[s].ingest_iv.lo,
                self.records[s].seq,
            ), reverse=True)
            winner = ranked[0]
            losers = ranked[1:]
            w = self.records[winner]
            reason = "sole"
            if losers:
                top = self.records[losers[0]]
                if w.authority != top.authority:
                    reason = "authority"
                elif w.ingest_iv.lo != top.ingest_iv.lo:
                    reason = "currency"
                else:
                    reason = "sequence"
            out.append(Resolution(entity, attribute, winner, losers, reason, at))
        return out

    # -- queries ---------------------------------------------------------
    def current(self, t: float, adjudicate: bool = True) -> List[Resolution]:
        ev = {self.event.seq[n] for n in self.event.stab(t)}
        ing = {self.ingest.seq[n] for n in self.ingest.stab(t)}
        cand = ev & ing
        cand -= set(self.tainted_at(t))
        seqs = sorted(cand)
        if not adjudicate:
            return [Resolution(self.records[s].entity, self.records[s].attribute, s, [], "raw", t)
                    for s in seqs]
        return self.adjudicate(seqs, t)

    def winners(self, t: float) -> List[int]:
        return [r.winner for r in self.current(t)]

    def history(self, t1: float, t2: float, consumer: float = INF) -> List[int]:
        seqs = [self.event.seq[n] for n in self.event.range_stab(t1, t2)]
        tainted = set(self.tainted_at(min(t2, consumer)))
        return sorted(s for s in seqs
                      if self.records[s].ingest_iv.lo <= consumer and s not in tainted)

    def duration(self, t1: float, t2: float, consumer: float = INF) -> Dict[Tuple[str, str], float]:
        """Sum resolved winner time in [t1,t2), clipping open ends to the window."""
        bounds = {t1, t2}
        for s in self.history(t1, t2, consumer):
            r = self.records[s]
            ev = r.effective_event_iv()
            if ev.overlaps(t1, t2):
                bounds.add(max(t1, min(t2, ev.lo)))
                bounds.add(max(t1, min(t2, ev.hi)))
        pts = sorted(bounds)
        out: Dict[Tuple[str, str], float] = {}
        for a, b in zip(pts, pts[1:]):
            if b <= a:
                continue
            mid = (a + b) / 2.0
            for res in self.current(mid):
                key = (res.entity, res.attribute)
                out[key] = out.get(key, 0.0) + (b - a)
        return out

    def count_changes(self, t1: float, t2: float, consumer: float = INF) -> int:
        """Count adjudication boundaries in [t1,t2), not raw records."""
        bounds = {t1, t2}
        for s in self.history(t1, t2, consumer):
            r = self.records[s]
            for x in (r.event_iv.lo, r.event_iv.hi, r.ingest_iv.lo, r.ingest_iv.hi):
                if t1 < x < t2:
                    bounds.add(x)
        pts = sorted(bounds)
        prev: Dict[Tuple[str, str], int] = {}
        changes = 0
        for a, b in zip(pts, pts[1:]):
            mid = (a + b) / 2.0
            cur = {(r.entity, r.attribute): r.winner for r in self.current(mid)}
            for key, win in cur.items():
                if key in prev and prev[key] != win:
                    changes += 1
            prev.update(cur)
        return changes

    def check_invariants(self) -> None:
        self.event.check_invariants()
        self.ingest.check_invariants()
        self.taint.check_invariants()
        for r in self.records:
            if r.seq < 0:
                raise AssertionError("record without seq")
            if r.parent is not None and not (0 <= r.parent < r.seq):
                raise AssertionError("parent must precede child")


# ---------------------------------------------------------------------------
# Lexical scoring shared by every arm (so the comparison isolates semantics)
# ---------------------------------------------------------------------------

TOKEN_RE = None


def tokenize(text: str) -> List[str]:
    global TOKEN_RE
    if TOKEN_RE is None:
        import re
        TOKEN_RE = re.compile(r"[a-z0-9]+")
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = [list(d) for d in docs]
        self.k1, self.b = k1, b
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        self.tf: List[Dict[str, int]] = []
        df: Dict[str, int] = {}
        for d in self.docs:
            m: Dict[str, int] = {}
            for tok in d:
                m[tok] = m.get(tok, 0) + 1
            self.tf.append(m)
            for tok in m:
                df[tok] = df.get(tok, 0) + 1
        self.df = df

    def idf(self, tok: str) -> float:
        n = self.df.get(tok, 0)
        return math.log(1.0 + (self.n - n + 0.5) / (n + 0.5))

    def score(self, qi: int, di: int) -> float:
        q = self.docs[qi]
        d = self.tf[di]
        dl = len(self.docs[di])
        s = 0.0
        for tok in q:
            f = d.get(tok, 0)
            if not f:
                continue
            s += self.idf(tok) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl)))
        return s
