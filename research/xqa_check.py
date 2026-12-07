"""Checks the xqa corpus by parsing it, not by trusting the constructor.

The constructor knows the answer because it chose the places. This file
recovers the answer from the rendered bytes with a separate parser, so a bug in
the layout, the marker placement or the question wording shows up as a
disagreement rather than as a self-consistent story. It also measures the two
shortcuts a task like this is vulnerable to:

    echo the tail    copy the place from the final fact
    copy any place   guess a place byte from anywhere in the context

Both must sit near 1/6 = 0.1667 or the corpus is not measuring the question.

Run: REBAR_DEV=cpu python xqa_check.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xqa
from xqa import (ENTS, DIST, PLACES, MARK_Q, MARK_A, MARK_E, MARK_S, HELD_TPL,
                 TEMPLATES, TRAIN_TPL, episode, gen_batch)

ENTALL = ENTS + DIST

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def parse_answer(txt, scratch):
    """Independent parse: facts from the byte stream, then the asked entity."""
    assert txt[0] == MARK_Q
    i, places_of = 1, {}
    while i + 2 < len(txt) and txt[i] in ENTALL and txt[i + 1] in PLACES \
            and txt[i + 2] == 10:
        places_of.setdefault(txt[i], []).append(txt[i + 1])
        i += 3
    facts_end = i
    end_q = txt.index(MARK_S) if scratch else txt.index(MARK_A)
    q = txt[facts_end:end_q]
    asked = [b for b in q if b in ENTS]
    if not asked:
        return None, places_of, facts_end, q
    ent = asked[-1]
    return places_of[ent][-1], places_of, facts_end, q


def main():
    rng = np.random.default_rng(0)
    draw = 2600

    for scratch in (0, 1):
        tails, sizes, seen_held, blind_hits, blind_n = 0, [], 0, 0, 0
        for _ in range(draw):
            mode = ("honest", "unseen", "swap", "absent")[int(rng.integers(0, 4))]
            txt, apos, sstart, slen, m = episode(rng, scratch, mode)
            got, places_of, facts_end, q = parse_answer(txt, scratch)

            # Every entity must move the same number of times, or the count
            # itself names the entity being asked and the question is optional.
            counts = {k: len(v) for k, v in places_of.items()}
            check(len(set(counts.values())) == 1,
                  "entities moved unequal times: the counts name the answer")
            check(counts[ENTS[m["asked"]]] == m["nfact"],
                  "asked entity has the wrong number of facts")
            # baseline for "ignore the question": always answer for one entity
            if mode != "swap":
                blind_hits += int(places_of[ENTS[0]][-1] == PLACES[m["answer"]])
                blind_n += 1

            check(txt[apos] == PLACES[m["answer"]],
                  "marker offset points at the wrong byte")
            check(txt[apos + 1] == MARK_E, "answer is not terminated")
            check(len(txt) <= 200, "episode longer than expected")

            if mode == "absent":
                check(q == b"", "absent mode still carries a question")
                check(places_of[ENTS[m["asked"]]][-1] == PLACES[m["answer"]],
                      "absent target is not the parsed last place")
                continue

            check(got == PLACES[m["answer"]],
                  "parser disagrees with the constructor's answer")
            check(any(b in ENTS for b in q), "question names no entity")
            if scratch:
                check(txt[sstart - 1] == MARK_S, "scratch block misplaced")
                lst = txt[sstart:sstart + slen]
                check(lst == bytes(places_of[ENTS[m["asked"]]]),
                      "scratch list is not the parsed place sequence")
                check(lst[-1] == PLACES[m["answer"]],
                      "answer is not the last element of the scratch list")
                check(sstart + slen + 1 == apos, "scratch and answer overlap")
            if mode == "honest":
                check(m["tpl"] in TRAIN_TPL, "honest draw used the held-out template")
            if mode == "unseen":
                seen_held += 1
                check(m["tpl"] == HELD_TPL, "unseen draw used a trained template")
            # the two shortcut baselines
            last_fact_place = txt[facts_end - 2]
            tails += int(last_fact_place == PLACES[m["answer"]])
            sizes.append(len(txt))

        check(0.10 <= tails / draw <= 0.24,
              "echo-the-tail baseline is %.3f, not near 1/6" % (tails / draw))
        # A fixed-entity guess is right for the 1/6 of questions that name that
        # entity, plus 5/6 * 1/6 by coincidence: 0.3056. That is the floor for
        # a reader that ignores the question. The floor for a model with no
        # information at all is the lower 1/6, since a place guess is free.
        check(abs(blind_hits / blind_n - 0.3056) <= 0.03,
              "fixed-entity guess scores %.3f, expected 0.3056"
              % (blind_hits / blind_n))
        check(seen_held > 0, "no held-out-template draw was produced")
        check(min(sizes) < max(sizes), "every episode is the same length")

    # every trained template is reachable, and the held-out one is not in it
    check(HELD_TPL not in TRAIN_TPL, "the held-out template is in the training set")
    check(len(set(TRAIN_TPL)) == 4 and len(TEMPLATES) == 5,
          "expected five templates, four trained")
    honest_tpls = set()
    rng2 = np.random.default_rng(7)
    for _ in range(400):
        _t, _a, _s, _l, m = episode(rng2, 0, "honest")
        honest_tpls.add(m["tpl"])
    check(honest_tpls == set(TRAIN_TPL), "honest draws do not cover the four templates")

    # mask coverage: supervised positions are exactly the scratch bytes and the
    # answer plus its terminator, nothing else
    for scratch in (0, 1):
        rng3 = np.random.default_rng(3)
        ids, mask, apos, sstart, slen, _dist = gen_batch(24, rng3, 128, scratch)
        for b in range(ids.shape[0]):
            want = set()
            if slen[b]:
                want |= set(range(int(sstart[b]) - 1, int(sstart[b]) + int(slen[b]) - 1))
            want |= {int(apos[b]) - 1, int(apos[b])}
            have = set(int(x) for x in mask[b].nonzero(as_tuple=True)[0])
            check(have == want, "mask covers %s, wanted %s" % (sorted(have), sorted(want)))
            check(int(apos[b]) + 2 <= 128, "answer runs past the sequence")

    # swap must move the answer, otherwise it is not a control
    rng4 = np.random.default_rng(11)
    moved = 0
    for _ in range(600):
        _t, _a, _s, _l, h = episode(rng4, 0, "honest")
        _t2, _a2, _s2, _l2, w = episode(rng4, 0, "swap")
        moved += int(h["answer"] != w["answer"])
    check(moved / 600 > 0.70,
          "swap changed the answer only %.3f of the time" % (moved / 600))

    # The distractor ladder. Extra entities that are never asked, each moving
    # exactly as often as the six that can be asked: the count then says nothing
    # about who the question is about. If a distractor moved a different number
    # of times, "answer for the rarest entity" would be right without reading
    # the question, which is the shortcut that scored 1.0 on `absent` before the
    # counts were equalised. `absent` must stay on the 0.3056 fixed-guess floor
    # here too, or the ladder is measuring the wrong thing.
    for nfact, ndist in ((1, 6), (1, 18), (2, 12)):
        xqa.NFACT, xqa.NDIST = nfact, ndist
        rng5 = np.random.default_rng(29)
        counts_seen, nent_seen, blind_hits, blind_n, q_clean = set(), set(), 0, 0, 0
        # 1800 draws, not 700: the blind floor is a proportion, so its standard
        # error is 0.020 at 700 and 0.012 at 1800, and a 0.04 tolerance is only
        # 2 SE at the smaller size. An unbiased corpus must not fail this check
        # one run in twenty.
        ndraw = 1800
        for _ in range(ndraw):
            mode = ("honest", "unseen", "swap", "absent")[int(rng5.integers(0, 4))]
            txt, apos, sstart, slen, m = episode(rng5, 0, mode)
            got, places_of, facts_end, q = parse_answer(txt, 0)
            counts = {k: len(v) for k, v in places_of.items()}
            counts_seen |= set(counts.values())
            nent_seen.add(len(places_of))
            q_clean += int(all(b not in DIST for b in q))
            check(txt[apos] == PLACES[m["answer"]],
                  "ladder %d/%d: marker offset points at the wrong byte"
                  % (nfact, ndist))
            if mode != "swap":
                blind_hits += int(places_of[ENTS[0]][-1] == PLACES[m["answer"]])
                blind_n += 1
            if mode != "absent":
                check(got == PLACES[m["answer"]],
                      "ladder %d/%d: parser disagrees with the answer" % (nfact, ndist))
        check(counts_seen == {nfact},
              "ladder %d/%d: distractor move counts %s differ from the askable ones"
              % (nfact, ndist, sorted(counts_seen)))
        check(nent_seen == {len(ENTS) + ndist},
              "ladder %d/%d: %s entities rendered, wanted %d"
              % (nfact, ndist, sorted(nent_seen), len(ENTS) + ndist))
        check(q_clean == ndraw, "ladder %d/%d: a question named a distractor" % (nfact, ndist))
        check(abs(blind_hits / blind_n - 0.3056) <= 0.04,
              "ladder %d/%d: fixed-entity guess scores %.3f, expected 0.3056"
              % (nfact, ndist, blind_hits / blind_n))
    xqa.NFACT, xqa.NDIST = 0, 0

    if fails:
        print("FAILED %d of %d checks" % (len(fails), n))
        for f in fails[:20]:
            print("  -", f)
        return 1
    print("OK %d checks" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
