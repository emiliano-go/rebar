"""Hermetic gates for training/fusion/data.py.

Checks that every generator's answer is present in its organ payload, that
train and held-out entity pools are disjoint, that rendering is deterministic
and typed, and that MQAR binds the queried key to the reported value.

Run: python training/fusion/data_test.py
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)


def main():
    rng = random.Random(0)
    for task in D.TASKS:
        for split in ("train", "heldout"):
            for _ in range(50):
                ctx, q, ans = D.gen_episode(rng, task, split)
                blob = D.render_context(ctx)
                check(ans, "%s/%s: empty answer" % (task, split))
                check(ans in blob,
                      "%s/%s: answer %r not in payload %r" % (task, split, ans, blob))
                check(blob == D.render_context(ctx),
                      "%s/%s: rendering is not deterministic" % (task, split))
    # pools are disjoint: held-out entities never train
    tr = set(D.NOUNS_TRAIN) | set(D.ADJ)
    he = set(D.NOUNS_HELD)
    check(not (tr & he), "train and held-out pools overlap: %r" % (tr & he))
    # MQAR binds key -> value
    for _ in range(100):
        ctx, q, ans = D.gen_episode(rng, "mqar", "train")
        key = q.split()[2].rstrip("?")
        bound = {f["key"]: f["value"] for f in ctx["facts"]}
        check(bound.get(key) == ans, "mqar: %r does not bind to %r" % (key, ans))
    # hard values are not drawn from the compound vocabulary
    D.HARD_VALUES = True
    ctx, q, ans = D.gen_episode(rng, "fact_recall", "train")
    check("_" not in ans, "hard value %r still compound" % ans)
    D.HARD_VALUES = False
    if FAILS:
        for f in FAILS[:10]:
            print("FAIL", f)
        print("DATA-TEST-FAIL %d" % len(FAILS))
        return 1
    print("DATA-TEST-DONE 0 fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
