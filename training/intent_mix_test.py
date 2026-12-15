"""Gates for the deterministic short-stream mix helper."""

import math

import intent_mix as M

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s" % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def raises(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return True
    return False


def main():
    counts = M.share_counts(100, {"oov": 0.2})
    gate("counts keep the base and size the shared pool",
         counts == {"base": 100, "oov": 25}, counts)
    gate("total equals base plus requested extras",
         sum(counts.values()) == 125, counts)
    gate("a zero share contributes nothing and keeps the total exact",
         M.share_counts(1, {"a": 0.05, "b": 0.0})
         == {"a": 0, "b": 0, "base": 1},
         M.share_counts(1, {"a": 0.05, "b": 0.0}))
    gate("share order does not change the apportionment",
         M.share_counts(100, {"a": 0.1, "b": 0.1})
         == M.share_counts(100, {"b": 0.1, "a": 0.1}))
    gate("no shares returns only the base",
         M.share_counts(12, {}) == {"base": 12})
    gate("negative shares are rejected",
         raises(lambda: M.share_counts(10, {"a": -0.5})))
    gate("non-finite shares are rejected",
         raises(lambda: M.share_counts(10, {"a": math.nan}))
         and raises(lambda: M.share_counts(10, {"a": math.inf})))
    gate("string shares are rejected",
         raises(lambda: M.share_counts(10, {"a": "0.2"})))
    gate("shares summing to one or more are rejected",
         raises(lambda: M.share_counts(10, {"a": 0.5, "b": 0.5}))
         and raises(lambda: M.share_counts(10, {"a": 1.0})))
    gate("the reserved base name cannot be a share",
         raises(lambda: M.share_counts(10, {"base": 0.5})))

    first = M.draw_pool(20, 5, "seed-1")
    gate("draw_pool is reproducible for a seed",
         first == M.draw_pool(20, 5, "seed-1"))
    gate("draw_pool samples without replacement when the pool is large enough",
         len(first) == 5 and len(set(first)) == 5, first)
    gate("draw_pool repeats when the request exceeds the pool",
         len(M.draw_pool(2, 7, "seed-1")) == 7)
    gate("float seeds do not collapse to the same stream",
         M.draw_pool(20, 5, 1.2) != M.draw_pool(20, 5, 1.7))

    pools = {"base": list(range(100)), "oov": list(range(40)),
             "replay": list(range(30))}
    order1, c1 = M.mix_pools(pools, {"oov": 0.2, "replay": 0.1}, seed=7)
    order2, c2 = M.mix_pools(pools, {"oov": 0.2, "replay": 0.1}, seed=7)
    gate("mix_pools is deterministic for a seed", order1 == order2 and c1 == c2)
    gate("mix order contains base then both pools",
         {name for name, _i in order1} == {"base", "oov", "replay"})
    gate("mix counts match the order length and requested shares",
         sum(c1.values()) == len(order1)
         and c1["oov"] == 29
         and c1["replay"] == 14, c1)
    gate("mix refuses a missing base pool",
         raises(lambda: M.mix_pools({"oov": [1]}, {"oov": 0.2}, 7)))
    gate("mix refuses a supplied pool with no share",
         raises(lambda: M.mix_pools({"base": [1], "oov": [1]},
                                    {"replay": 0.1}, 7)))
    gate("mix refuses a share naming a missing pool",
         raises(lambda: M.mix_pools({"base": [1]}, {"oov": 0.2}, 7)))
    gate("mix refuses an empty requested pool",
         raises(lambda: M.mix_pools({"base": list(range(10)), "oov": []},
                                    {"oov": 0.5}, 7)))
    gate("an extra pool changes the competing total (documented)",
         M.mix_pools({"base": list(range(100)), "oov": list(range(100))},
                     {"oov": 0.2}, 7)[1]["oov"]
         != M.mix_pools({"base": list(range(100)), "oov": list(range(100)),
                         "replay": list(range(100))},
                        {"oov": 0.2, "replay": 0.1}, 7)[1]["oov"])

    print("INTENT-MIX-OK" if not FAILS
          else "INTENT-MIX-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
