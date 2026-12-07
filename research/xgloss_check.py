"""Independent check for xgloss.py.

Re-derives every answer from the rendered bytes instead of trusting the
constructor, and measures the two floors so a later reading cannot mistake a
constant string for a capability.

The parse is deliberately a different code path: it walks the context looking
for "<E> <word>\\n" triples and then takes the entity that appears after the
context as the one being asked. The constructor never looks at the bytes, so a
disagreement means one of the two is wrong.

Run: REBAR_DEV=cpu python xgloss_check.py [--draw N]
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("REBAR_DEV", "cpu")
import xgloss as G  # noqa: E402

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def parse(txt):
    """Return (entities_in_order, words_by_entity, question_entity_or_None)."""
    order, words = [], {}
    i = 1
    while i + 1 < len(txt) and txt[i] in G.ENTS and txt[i + 1] == 32:
        j = txt.index(b"\n", i)
        w = txt[i + 2:j]
        if w not in G.WORDS:
            break
        order.append(txt[i])
        words[txt[i]] = w
        i = j + 1
    head = txt[i:txt.index(bytes([G.MARK_A]))]
    asked = None
    for b in head:
        if b in G.ENTS:
            asked = b
    return order, words, asked, head, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int, default=1500)
    a = ap.parse_args()
    rng = np.random.default_rng(3)

    # ---- 1. the constructor and the parser must agree -------------------
    for _ in range(a.draw):
        mode = G.MODES[int(rng.integers(0, len(G.MODES)))]
        txt, apos, alen, m = G.episode(rng, mode)
        order, words, asked, head, ctx_end = parse(txt)

        check(len(order) == len(G.ENTS), "context does not hold every entity once")
        check(sorted(order) == sorted(G.ENTS), "an entity appears twice or is missing")
        check(len(txt) <= 128, "example longer than the 128-byte sequence")
        check(txt[apos - 1] == G.MARK_A, "answer does not start after the marker")
        check(apos + alen == len(txt) - 1, "answer length disagrees with the tail")
        check(txt[apos + alen] == G.MARK_E, "answer does not end with the terminator")

        # the composed sentence is never a span of the prompt: " is " is new
        check(G.JOIN not in txt[1:ctx_end], "the connective is in the context")
        check(m["answer"] not in txt[:apos], "the answer is a substring of the prompt")
        check(G.JOIN in m["answer"], "the answer carries no connective")
        check(8 <= len(m["answer"]) <= 10, "answer length outside 8..10")

        if mode == "absent":
            check(asked is None, "absent mode still names an entity")
            # the asked entity is unobservable here, so the target can only be
            # checked against the constructor's own record
            check(m["answer"][:1] == G.ENTS[m["asked"]:m["asked"] + 1],
                  "absent answer does not name the asked entity")
            check(m["answer"][5:] == words[G.ENTS[m["asked"]]],
                  "absent answer's adjective is not the entity's")
        else:
            check(asked is not None, "a question was asked but no entity was named")
            want = bytes([asked]) + G.JOIN + words[asked]
            check(want == m["answer"],
                  "parser and constructor disagree: %r vs %r" % (want, m["answer"]))
            ok_tpl = (m["tpl"] == G.HELD_TPL) if mode == "unseen" else (m["tpl"] in G.TRAIN_TPL)
            check(ok_tpl, "wrong template family for the mode")

    # ---- 2. the held-out phrasing never trains --------------------------
    seen = set()
    train_rng = np.random.default_rng(11)
    for _ in range(600):
        _txt, _ap, _al, m = G.episode(train_rng, "honest")
        seen.add(m["tpl"])
    check(G.HELD_TPL not in seen, "the held-out template appears in training draws")
    check(seen == set(G.TRAIN_TPL), "a training template is never drawn")

    # ---- 3. the mask supervises the answer and nothing else -------------
    ids, mask, apos, alen = G.gen_batch(6, np.random.default_rng(5), 128)
    for b in range(6):
        ap, al = int(apos[b]), int(alen[b])
        row = mask[b].tolist()
        check(row[ap - 1:ap + al] == [True] * (al + 1),
              "answer bytes or the terminator are not supervised")
        check(sum(row) == al + 1, "the mask supervises bytes outside the answer")

    # ---- 4. the two floors, computed not assumed ------------------------
    # a constant string "<E0> is <w0>" is right only when E0 is asked, 1/6,
    # and then it is right about the adjective as well
    floor_fixed = 1.0 / len(G.ENTS)
    check(abs(floor_fixed - 0.16666666) < 1e-6, "fixed-entity floor is not 1/6")
    hit = 0
    frng = np.random.default_rng(9)
    for _ in range(a.draw):
        _txt, _ap, _al, m = G.episode(frng, "honest")
        const = G.ENTS[0:1] + G.JOIN + G.WORDS[m["words"][0]]
        hit += int(const == m["answer"])
    check(abs(hit / a.draw - floor_fixed) < 0.03,
          "fixed-entity baseline scores %.3f, expected %.4f" % (hit / a.draw, floor_fixed))

    # the tracker plot in the docstring is only right if the entities are
    # asked uniformly
    asked = []
    urng = np.random.default_rng(13)
    for _ in range(1200):
        _txt, _ap, _al, m = G.episode(urng, "honest")
        asked.append(m["asked"])
    check(max(asked.count(i) for i in range(6)) / 1200.0 < 0.22,
          "the asked entity is not uniform")

    print("floors: fixed-entity %.4f, constant baseline %.4f" % (floor_fixed, hit / a.draw))
    if fails:
        print("FAIL %d of %d" % (len(fails), n))
        for f in fails[:12]:
            print("  -", f)
        return 1
    print("OK %d checks" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
