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

    # locate_answer is the pointer-supervision target: it must land exactly on
    # the answer, including the copy task whose question carries an offset into
    # a payload that render_context prefixes.
    for task in D.TASKS:
        for split in ("train", "heldout"):
            for _ in range(50):
                ctx, q, ans = D.gen_episode(rng, task, split)
                blob = D.render_context(ctx)
                s = D.locate_answer(blob, q, ans)
                check(s is not None and blob[s:s + len(ans)] == ans,
                      "%s/%s: locate_answer misses %r in %r"
                      % (task, split, ans, blob))
    # ---- split leakage -------------------------------------------------
    # (a) command_value answers: the held-out bucket is reserved, so no
    # held-out answer string is ever a training answer.
    # The answer *string* vocabulary is shared on purpose (a held-out value can
    # be a distractor elsewhere); the binding (field, answer) is what must not
    # cross, so that is the set compared.
    tr_ans, he_ans = set(), set()
    for _ in range(2000):
        _, q, ans = D.gen_episode(rng, "command_value", "train")
        field = q.split()[-1].rstrip("?")
        tr_ans.add((field, ans))
        check(D._bucket(field + "=" + ans) % 5 != D.HELDOUT_BUCKET,
              "train answer %r is in the held-out bucket" % ans)
        _, q, ans = D.gen_episode(rng, "command_value", "heldout")
        field = q.split()[-1].rstrip("?")
        he_ans.add((field, ans))
        check(D._bucket(field + "=" + ans) % 5 == D.HELDOUT_BUCKET,
              "held-out answer %r is not in the reserved bucket" % ans)
    check(not (tr_ans & he_ans),
          "command_value bindings cross the split: %r" % (tr_ans & he_ans))
    # (b) entity pools and question templates are disjoint for the
    # fact/span/structured family.
    check(not (set(D.NOUNS_TRAIN) & set(D.NOUNS_HELD)), "noun pools overlap")
    check(not (set(D.FIELDS_TRAIN) & set(D.FIELDS_HELD)), "field pools overlap")
    check(not (set(D.TEMPLATES_TRAIN) & set(D.TEMPLATES_HELD)),
          "question templates overlap")
    # (c) no rendered payload is byte-identical across the split: a
    # duplicate would make a held-out episode a memorised training one.
    tr_ctx, he_ctx = set(), set()
    for _ in range(600):
        tr_ctx.add(D.render_context(D.gen_episode(rng, "fact_recall", "train")[0]))
        he_ctx.add(D.render_context(D.gen_episode(rng, "fact_recall", "heldout")[0]))
        tr_ctx.add(D.render_context(D.gen_episode(rng, "span", "train")[0]))
        he_ctx.add(D.render_context(D.gen_episode(rng, "span", "heldout")[0]))
    check(not (tr_ctx & he_ctx),
          "rendered payloads cross the split: %r" % (tr_ctx & he_ctx))

    if FAILS:
        for f in FAILS[:10]:
            print("FAIL", f)
        print("DATA-TEST-FAIL %d" % len(FAILS))
        return 1
    print("DATA-TEST-DONE 0 fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
