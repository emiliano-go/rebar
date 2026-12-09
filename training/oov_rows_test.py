"""Gate: the unseen-value control measures copying, not recall.

The control is only worth anything if a gain on it cannot come from having seen
the values. That rests on one property - the scoring pool and the training pool
share no value - and on the arbiter, because a row the doorman would refuse is
not a legal target however plausible it looks. Both are written down here rather
than left in a comment, because a later edit to either pool could quietly turn
the column into a memory test and no run would say so.

It also pins the two shapes: an identity draw must come out with the text saying
the target, a paraphrase draw must not, and the same seed must build the same
rows. No model and no device, so it runs in a couple of seconds - the only cost
is the handful of doorman calls that prove a target executes.
"""
import oov_rows

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s"
              % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def main():
    # 1. the property the whole control rests on: the pools do not overlap
    for slot in ("a", "b", "p", "m", "bk"):
        shared = set(oov_rows.EVAL[slot]) & set(oov_rows.TRAIN[slot])
        gate("the %s pools share no value" % slot, not shared, sorted(shared))
    shared_facts = set(oov_rows.FACTS["eval"]) & set(oov_rows.FACTS["train"])
    gate("the fact pairs share no value", not shared_facts, sorted(shared_facts))

    # 2. a value in either pool is absent from the corpus's own lists. The
    #    scoring side is what validity rests on; the training side matters for
    #    the experiment's power, because a "new" value that was in fact trained
    #    on teaches nothing. Both are checked - the first version of this
    #    control had five scoring values that were in the lists, and only this
    #    gate said so.
    trained = (set(oov_rows.D.SHOPPING_ITEMS) | set(oov_rows.D.PEOPLE)
               | set(oov_rows.D.MEDS) | set(oov_rows.D.BOOKS)
               | set(oov_rows.D.EXPENSE_ITEMS))
    for where, pools in (("scoring", oov_rows.EVAL), ("training", oov_rows.TRAIN)):
        overlap = {v for vals in pools.values() for v in vals} & trained
        gate("no %s value is in the trained lists" % where, not overlap,
             sorted(overlap))

    # 2b. the generated values an ablation trains on hold the same property:
    #     none is a trained word, a day, a time or a scoring value. This is what
    #     keeps a bigger ablation honest rather than merely bigger - a generated
    #     value that collided with a list would be training on recall.
    rng = __import__("random").Random(3)
    words = {slot: oov_rows.expand(oov_rows.TRAIN, slot, 60, rng)
             for slot in ("a", "b", "p", "m", "bk")}
    never = {str(v).lower() for v in trained} \
        | {str(v).lower() for v in (list(oov_rows.D.DAYS) + list(oov_rows.D.TIMES))} \
        | {v.lower() for vals in oov_rows.EVAL.values() for v in vals}
    bad_word = {slot: sorted({w for w in ws if w.lower() in never})
                for slot, ws in words.items()}
    gate("no generated value is a trained word, day, time or scoring value",
         not any(bad_word.values()), bad_word)
    gate("generated values are distinct within a slot",
         all(len({w.lower() for w in ws}) == len(ws) for ws in words.values()))

    # 3. the same seed builds the same rows
    first, _ = oov_rows.build(12, 7, 0.5, "eval")
    second, _ = oov_rows.build(12, 7, 0.5, "eval")
    gate("the same seed builds the same rows",
         [r["target"] for r in first] == [r["target"] for r in second])

    # 4. the two shapes come out as the two shapes
    identity, _ = oov_rows.build(12, 7, 1.0, "eval")
    paraphrase, _ = oov_rows.build(12, 7, 0.0, "eval")
    gate("an identity draw says the target itself",
         all(r["text"] == r["target"] for r in identity),
         [r["text"] for r in identity[:2]])
    gate("a paraphrase draw does not",
         all(r["text"] != r["target"] for r in paraphrase),
         [r["text"] for r in paraphrase[:2]])

    # 5. the arbiter's rows really execute: checked from the target's side, which
    #    is one step stronger than re-running the same verify_combo
    ctl = oov_rows.D._fresh_ctl("/tmp/rebar_oov_gate")
    for row in first[:3]:
        res = ctl.handle(row["target"])
        gate("the target executes: %r" % row["target"],
             res.get("status") in ("done", "pending_confirm"),
             res.get("status"))

    # 6. every row says where it came from
    gate("every row is marked oov",
         all(r.get("kind") == "oov" for r in first))

    print("OOV-OK" if not FAILS else "OOV-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
