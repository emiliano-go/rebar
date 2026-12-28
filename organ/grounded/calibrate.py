"""Fit the chooser's combiner on labelled examples, then test on topics it has not seen.

    python -m organ.grounded.calibrate [--n 400]

To adapt to real use, add labelled (question, documents, right sentences) rows to the fit set
and run it again; the weights file is the only thing that changes.
"""
from __future__ import annotations

import argparse
import json
import math

from organ.grounded.choose import WEIGHTS, features, probability
from organ.grounded.examples import make
from organ.grounded.quote import spans


def table(examples, reader, ranker):
    out = []
    for question, docs, gold in examples:
        pool = spans(docs)
        rows = features(question, docs, pool, reader, ranker)
        labels = [docs[s.src][s.start:s.start + s.length] in gold for s in pool]
        out.append((rows, labels))
    return out


def fit(data, steps=4000, rate=0.3, ridge=1e-3):
    flat = [(r, y) for rows, labels in data for r, y in zip(rows, labels)]
    w = [0.0] * len(flat[0][0])
    for _ in range(steps):
        g = [ridge * v for v in w]
        for row, y in flat:
            d = (probability(row, w) - y) / len(flat)
            g = [a + d * x for a, x in zip(g, row)]
        w = [a - rate * b for a, b in zip(w, g)]
    return w


def score(data, weights, threshold):
    right = wrong = declined_ok = missed = answerable = unanswerable = 0
    for rows, labels in data:
        ps = sorted(((probability(r, weights), i) for i, r in enumerate(rows)), reverse=True)
        best = [(p, i) for p, i in ps[:2] if p >= threshold]
        if len(best) == 2 and best[1][0] < best[0][0] - 0.15:
            best = best[:1]
        picks = [i for _, i in best]
        if any(labels):
            answerable += 1
            right += bool(picks) and all(labels[i] for i in picks)
            missed += not picks
            wrong += bool(picks) and not all(labels[i] for i in picks)
        else:
            unanswerable += 1
            declined_ok += not picks
    return {"answerable": answerable, "right": right, "wrong_quote": wrong, "wrongly_declined": missed,
            "unanswerable": unanswerable, "declined": declined_ok}


def main() -> None:
    import os
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    from model.rust_encoder import MODELS, Ranker, Reader

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    n = ap.parse_args().n
    reader, ranker = Reader(MODELS / "reader"), Ranker(MODELS / "ranker")
    dev = table(make("dev", n, 1), reader, ranker)
    weights = fit(dev)

    def quality(t):
        s = score(dev, weights, t)
        return s["right"] + s["declined"] - 2 * s["wrong_quote"]      # a wrong quote costs most
    threshold = max((i / 100 for i in range(10, 96)), key=quality)
    WEIGHTS.write_text(json.dumps({"weights": weights, "threshold": threshold, "fit_on": f"dev {n}"}))
    test = table(make("test", n, 2), reader, ranker)
    print("weights", [round(w, 2) for w in weights], "threshold", threshold)
    print("dev ", score(dev, weights, threshold))
    print("TEST", score(test, weights, threshold))


if __name__ == "__main__":
    main()
