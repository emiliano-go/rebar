"""What can a model score on `absent` episodes without reading a question?

xqa.py's final records show absent tracking honest at the long rungs
(d12: honest 0.4375, absent 0.4375), which cannot be squared with the
readout being 1/6 by luck. This script reproduces the exact episodes that
evaluate() draws (same seed, same n, same mode order) and scores fixed
strategies on them, so the number can be explained or exposed as a leak.

Nothing is trained; this runs on CPU and takes about a second.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xqa
from xqa import PLACES, episode

N_PER = 64          # xqa.evaluate default in the ladders on disk
SEED = 17           # evaluate()'s default
MODES = ("honest", "unseen", "swap", "absent")


def episodes(ndist, mode, n=N_PER, seed=SEED):
    xqa.NDIST = ndist
    xqa.NFACT = 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        txt, apos, _ss, _sl, meta = episode(rng, 0, mode)
        out.append((txt, meta))
    return out


def strategies(txt, meta):
    """Candidate fixed rules, each returning a place byte or None.

    Every rule is something a model could do without knowing which entity
    was asked, so any rule that scores well here is a leak in the episode
    and not evidence of reading.
    """
    ans = meta["answer"]
    ents = xqa.ENTS + xqa.DIST
    # A fact line is exactly two bytes, entity then place. The `%c at?`
    # question template also starts with an entity letter, so length and
    # a valid place byte are both required or the question reads as a fact.
    lines = [ln for ln in txt[1:].split(b"\n")
             if len(ln) == 2 and ln[:1] in ents and ln[1:2] in PLACES]
    # last place byte printed in the fact block
    tail = PLACES.index(lines[-1][1:2]) if lines else None
    # place of line k, for the few positions worth checking
    by_line = {}
    for k in range(len(lines)):
        by_line["line%d" % k] = PLACES.index(lines[k][1:2])
    # One rule per entity: answer with that entity's place. Any of these that
    # scores well on `absent` is the model seeing the asker without a question.
    for ent in ents:
        for ln in lines:
            if ln[:1] == ent:
                by_line["ent%c" % ent] = PLACES.index(ln[1:2])
                break
    # most frequent place value in the block (ties -> lowest)
    counts = [0] * len(PLACES)
    for ln in lines:
        counts[PLACES.index(ln[1:2])] += 1
    modal = int(np.argmax(counts))
    rarest = int(np.argmin(counts))
    return {"tail": tail, "modal": modal, "rarest": rarest, **by_line}


def run(ndist):
    rows = {}
    for mode in MODES:
        eps = episodes(ndist, mode)
        acc = {}
        nrule = {}
        for txt, meta in eps:
            s = strategies(txt, meta)
            for k, v in s.items():
                if k in ("asked_ents",):
                    continue
                if v is None:
                    continue
                nrule[k] = nrule.get(k, 0) + 1
                acc[k] = acc.get(k, 0) + int(v == meta["answer"])
        # every fixed place, including the trivial constant answer
        for p in range(len(PLACES)):
            acc["const%d" % (p + 1)] = sum(
                1 for _t, m in eps if m["answer"] == p)
            nrule["const%d" % (p + 1)] = len(eps)
        ans_hist = [0] * len(PLACES)
        for _t, m in eps:
            ans_hist[m["answer"]] += 1
        best = max((v, k) for k, v in acc.items() if nrule.get(k))
        rows[mode] = {
            "best_rule": best[1],
            "best_acc": round(best[0] / nrule[best[1]], 4),
            "n": len(eps),
            "acc": {k: round(v / nrule[k], 4) for k, v in sorted(acc.items())
                    if nrule.get(k)},
            "ans_hist": ans_hist,
            "mean_lines": round(float(np.mean([len(t.split(b"\n")) - 1
                                               for t, _m in eps])), 2),
        }
    return rows


def main():
    import json
    out = {}
    for ndist in (0, 6, 12):
        out["ndist%d" % ndist] = run(ndist)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()


def dist_stats(ndist, n=N_PER, seed=SEED):
    """Byte distance from the question's entity byte to the place byte it must read.

    The layout is MARK_Q, then N lines of three bytes (name, place, newline),
    then the question, MARK_A, and the answer.
    The question's identifying byte is somewhere inside the question, so the
    distance depends on the template as well as on which line carries the asked
    name. Measured here rather than derived, because the template offset is not
    0 and a formula that ignores it understates the span.
    """
    xqa.NDIST = ndist
    xqa.NFACT = 1
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n):
        txt, _apos, _ss, _sl, meta = episode(rng, 0, "honest")
        nents = len(xqa.ENTS) + min(ndist, len(xqa.DIST))
        qstart = 3 * nents + 1
        ent_byte = bytes([xqa.ENTS[meta["asked"]]])
        ent_pos = txt.index(ent_byte, qstart)
        line = ent_byte + bytes([xqa.PLACES[meta["answer"]]])
        line_pos = txt.rindex(line, 0, qstart)
        ds.append(ent_pos - (line_pos + 1))
    ds.sort()
    return {"n": n, "mean": round(sum(ds) / len(ds), 2), "min": ds[0],
            "max": ds[-1], "median": ds[len(ds) // 2]}


if __name__ == "__main__":
    import json as _json
    print(_json.dumps({("d%d" % k): dist_stats(k) for k in (0, 6, 12)}, indent=1))
