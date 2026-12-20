#!/usr/bin/env python3
"""Unit and property tests for the IIMT prototype.

Run:  TMPDIR=/data/agent-work/tmp python3 -m unittest -v test_iimt
"""
import random
import unittest

from iimt import (
    COMPLETED, INF, ONGOING, STANDING, Interval, IntervalTreap, MemoryIndex,
    MemoryRecord, intervals_contain, merge_intervals,
)


class Rng:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def range(self, n):
        return self.r.randrange(n)

    def choice(self, seq):
        return self.r.choice(list(seq))


def rec(rid, entity, attribute, value, ev, ing, aspect=STANDING, authority=0,
        parent=None, taint=(), payload=None):
    return MemoryRecord(
        rid=rid, entity=entity, attribute=attribute, value=value,
        payload=payload or (entity + " " + attribute + " " + value),
        event_iv=Interval(*ev), ingest_iv=Interval(*ing), aspect=aspect,
        authority=authority, parent=parent, taint_ivs=[Interval(*x) for x in taint])


class TreapTests(unittest.TestCase):
    def test_stab_matches_brute_force(self):
        for seed in (1, 7, 42):
            rng = Rng(seed)
            tr = IntervalTreap()
            ivs = []
            for i in range(300):
                lo = rng.range(200)
                hi = lo + 1 + rng.range(40)
                tr.insert(lo, hi, i)
                ivs.append((lo, hi))
            tr.check_invariants()
            for t in range(240):
                got = sorted(tr.seq[n] for n in tr.stab(t))
                want = sorted(i for i, (lo, hi) in enumerate(ivs) if lo <= t < hi)
                self.assertEqual(got, want, "seed %d t %d" % (seed, t))

    def test_range_stab_matches_brute_force(self):
        rng = Rng(99)
        tr = IntervalTreap()
        ivs = []
        for i in range(200):
            lo = rng.range(100)
            hi = lo + 1 + rng.range(25)
            tr.insert(lo, hi, i)
            ivs.append((lo, hi))
        for _ in range(100):
            a = rng.range(120)
            b = a + 1 + rng.range(30)
            got = sorted(tr.seq[n] for n in tr.range_stab(a, b))
            want = sorted(i for i, (lo, hi) in enumerate(ivs) if lo < b and hi > a)
            self.assertEqual(got, want, "window %d %d" % (a, b))

    def test_determinism(self):
        def build():
            tr = IntervalTreap()
            for i, (lo, hi) in enumerate([(5, 9), (1, 3), (5, 20), (0, 2), (7, 8)]):
                tr.insert(lo, hi, i)
            return [(tr.lo[n], tr.hi[n], tr.seq[n], tr.prio[n]) for n in tr.stab(5)]

        self.assertEqual(build(), build())
        tr = IntervalTreap()
        for i, (lo, hi) in enumerate([(5, 9), (1, 3), (5, 20), (0, 2), (7, 8)]):
            tr.insert(lo, hi, i)
        tr.check_invariants()
        self.assertEqual(tr.max_hi(), 20)

    def test_empty_treap(self):
        tr = IntervalTreap()
        self.assertEqual(tr.stab(0), [])
        self.assertEqual(tr.range_stab(0, 10), [])
        self.assertEqual(tr.max_hi(), -INF)
        tr.check_invariants()


class TaintTests(unittest.TestCase):
    def test_taint_intersection_at_consumer_time(self):
        m = MemoryIndex()
        s = m.add(rec("a", "e", "a", "v1", (0, 10), (0, 10)))
        self.assertEqual([r.winner for r in m.current(5)], [s])
        self.assertEqual(m.revoke(s, 6), 1)
        self.assertEqual([r.winner for r in m.current(5)], [s])   # before revocation
        self.assertEqual([r.winner for r in m.current(6)], [])    # at revocation
        self.assertEqual([r.winner for r in m.current(9)], [])
        # taint is an interval record, not a deletion
        self.assertEqual(len(m.records), 1)
        self.assertTrue(intervals_contain(m.records[0].taint_ivs, 9))

    def test_propagation_and_monotone_amortization(self):
        m = MemoryIndex()
        root = m.add(rec("r", "f", "a", "root", (0, 100), (0, 100)))
        c1 = m.add(rec("c1", "f", "a", "c1", (0, 100), (1, 100), parent=root))
        c2 = m.add(rec("c2", "f", "a", "c2", (0, 100), (2, 100), parent=c1))
        other = m.add(rec("o", "g", "a", "other", (0, 100), (3, 100)))
        self.assertEqual(m.revoke(root, 10), 3)   # root, c1, c2
        self.assertEqual(m.revoke(root, 10), 0)   # pruned: already tainted
        self.assertEqual(m.revoke(c2, 10), 0)
        self.assertFalse(m.records[other].taint_ivs)
        self.assertEqual(m.tainted_at(10), [root, c1, c2])
        self.assertEqual(m.tainted_at(9), [])

    def test_revocation_is_auditable_and_recoverable_by_rederivation(self):
        m = MemoryIndex()
        src = m.add(rec("src", "f", "a", "v1", (0, 10), (0, 10), authority=5))
        d1 = m.add(rec("d1", "f", "a", "v1", (0, 10), (1, 10), authority=4, parent=src))
        m.revoke(src, 5)
        self.assertEqual([r.winner for r in m.current(6)], [])
        # a new untainted re-derivation re-admits a version
        d2 = m.add(rec("d2", "f", "a", "v1", (0, 10), (7, 10), authority=4))
        self.assertEqual([r.winner for r in m.current(8)], [d2])
        self.assertEqual(m.records[src].taint_ivs, [Interval(5, INF)])


class AdjudicationTests(unittest.TestCase):
    def test_authority_beats_recency(self):
        m = MemoryIndex()
        old = m.add(rec("old", "e", "a", "v1", (0, 20), (0, 20), authority=3))
        new = m.add(rec("new", "e", "a", "v2", (5, 20), (5, 20), authority=1))
        res = m.current(10)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].winner, old)
        self.assertEqual(res[0].losers, [new])
        self.assertEqual(res[0].reason, "authority")

    def test_equal_authority_is_currency_then_sequence(self):
        m = MemoryIndex()
        a = m.add(rec("a", "e", "a", "v1", (0, 20), (0, 20), authority=2))
        b = m.add(rec("b", "e", "a", "v2", (0, 20), (5, 20), authority=2))
        res = m.current(10)[0]
        self.assertEqual(res.winner, b)
        self.assertEqual(res.reason, "currency")
        c = m.add(rec("c", "e", "a", "v3", (0, 20), (5, 20), authority=2))
        res = m.current(10)[0]
        self.assertEqual(res.winner, c)
        self.assertEqual(res.reason, "sequence")

    def test_losers_are_kept(self):
        m = MemoryIndex()
        a = m.add(rec("a", "e", "a", "v1", (0, 20), (0, 20), authority=2))
        b = m.add(rec("b", "e", "a", "v2", (0, 20), (5, 20), authority=1))
        self.assertEqual(len(m.records), 2)
        self.assertEqual(m.current(10)[0].losers, [b])
        self.assertEqual(m.history(0, 20), [a, b])


class SupersessionTests(unittest.TestCase):
    def test_close_superseded_closes_earlier_ingest(self):
        m = MemoryIndex()
        a = m.add(rec("a", "e", "a", "v1", (0, INF), (0, INF), authority=1))
        b = m.add(rec("b", "e", "a", "v2", (0, INF), (5, INF), authority=1))
        m.close_superseded()
        self.assertEqual(m.records[a].ingest_iv, Interval(0, 5))
        self.assertEqual(m.records[b].ingest_iv, Interval(5, INF))
        self.assertEqual([r.winner for r in m.current(3)], [a])
        self.assertEqual([r.winner for r in m.current(6)], [b])

    def test_low_authority_late_version_does_not_close_high(self):
        m = MemoryIndex()
        a = m.add(rec("a", "e", "a", "v1", (0, INF), (0, INF), authority=3))
        b = m.add(rec("b", "e", "a", "v2", (0, INF), (5, INF), authority=1))
        m.close_superseded()
        self.assertEqual(m.records[a].ingest_iv, Interval(0, INF))
        self.assertEqual(m.records[b].ingest_iv, Interval(5, INF))
        self.assertEqual([r.winner for r in m.current(6)], [a])
        self.assertEqual(m.current(6)[0].losers, [b])


class ClockTests(unittest.TestCase):
    def test_event_clock_and_ingest_clock_intersection(self):
        m = MemoryIndex()
        late = m.add(rec("late", "e", "a", "v", (0, 100), (50, 100)))
        self.assertEqual([r.winner for r in m.current(10)], [])   # not ingested yet
        self.assertEqual([r.winner for r in m.current(60)], [late])
        ended = m.add(rec("ended", "e", "b", "v", (0, 40), (0, 100)))
        self.assertEqual([r.winner for r in m.current(50) if r.attribute == "b"], [])

    def test_aspect_open_ends(self):
        m = MemoryIndex()
        standing = m.add(rec("s", "e", "standing", "v", (0, INF), (0, 10), aspect=STANDING))
        ongoing = m.add(rec("o", "e", "ongoing", "v", (0, INF), (0, 10), aspect=ONGOING))
        done = m.add(rec("c", "e", "completed", "v", (0, 5), (0, 10), aspect=COMPLETED))
        at = {r.attribute: r.winner for r in m.current(8)}
        self.assertEqual(at.get("standing"), standing)
        self.assertEqual(at.get("ongoing"), ongoing)
        self.assertNotIn("completed", at)

    def test_duration_clips_open_ends_to_window(self):
        m = MemoryIndex()
        m.add(rec("s", "e", "a", "v", (0, INF), (0, 10), aspect=STANDING))
        d = m.duration(4, 8)
        self.assertEqual(d[("e", "a")], 4.0)   # clipped to [4,8), inf never wins
        self.assertFalse(any(v == INF for v in d.values()))

    def test_count_changes_counts_boundaries_not_records(self):
        m = MemoryIndex()
        m.add(rec("a", "e", "a", "v1", (0, 4), (0, 4), authority=2))
        m.add(rec("b", "e", "a", "v2", (4, 8), (4, 8), authority=2))
        m.add(rec("c", "e", "a", "v3", (8, 12), (8, 12), authority=2))
        self.assertEqual(m.count_changes(0, 12), 2)


class QueryNaiveEquivalence(unittest.TestCase):
    def naive_current(self, m, t):
        alive = []
        for r in m.records:
            ev = r.effective_event_iv()
            if ev.contains(t) and r.ingest_iv.contains(t) and not intervals_contain(r.taint_ivs, t):
                alive.append(r.seq)
        groups = {}
        for s in alive:
            r = m.records[s]
            groups.setdefault((r.entity, r.attribute), []).append(s)
        out = []
        for key, g in sorted(groups.items()):
            out.append(max(g, key=lambda s: (m.records[s].authority, m.records[s].ingest_iv.lo, s)))
        return sorted(out)

    def test_random_queries_match_naive(self):
        for seed in (3, 11, 29):
            rng = Rng(seed)
            m = MemoryIndex()
            for i in range(120):
                lo = rng.range(100)
                ev_hi = INF if rng.range(8) == 0 else lo + 1 + rng.range(30)
                ing_lo = rng.range(100)
                ing_hi = INF if rng.range(8) == 0 else ing_lo + 1 + rng.range(30)
                parent = rng.choice([None] + list(range(max(0, i - 5), i))) if i else None
                m.add(rec("r%d" % i, "e%d" % rng.range(6), "a%d" % rng.range(3),
                          "v%d" % i, (lo, ev_hi), (ing_lo, ing_hi),
                          aspect=rng.choice([STANDING, ONGOING, COMPLETED]),
                          authority=rng.range(4), parent=parent))
            for _ in range(30):
                if m.records and rng.range(3) == 0:
                    m.revoke(rng.range(len(m.records)), rng.range(120))
            m.check_invariants()
            for t in range(0, 130, 3):
                got = sorted(r.winner for r in m.current(t))
                self.assertEqual(got, self.naive_current(m, t), "seed %d t %d" % (seed, t))


class IntervalTests(unittest.TestCase):
    def test_merge_and_clip(self):
        self.assertEqual(merge_intervals([Interval(0, 2), Interval(1, 5), Interval(6, 7)]),
                         [Interval(0, 5), Interval(6, 7)])
        self.assertIsNone(Interval(5, 10).clip(0, 5))
        self.assertEqual(Interval(0, INF).clip(3, 9), Interval(3, 9))
        self.assertEqual(Interval(0, INF).length(), INF)


if __name__ == "__main__":
    unittest.main()
