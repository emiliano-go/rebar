"""Fit the chooser and the checker's cut-off on labelled examples, then test on unseen topics.

    python -m organ.grounded.calibrate [--n 400]

To adapt to real use, add labelled (question, documents, right sentences) rows to the fit set
and run it again; the weights file is the only thing that changes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from organ.grounded import web_examples
from organ.grounded.choose import VERIFIER, WEIGHTS, features, probability
from organ.grounded.examples import make
from organ.grounded.quote import spans


def table(examples, reader, ranker, verifier):
    out = []
    for question, docs, gold in examples:
        pool = spans(docs)
        sentences = [docs[s.src][s.start:s.start + s.length] for s in pool]
        out.append((features(question, docs, pool, reader, ranker), verifier(question, sentences),
                    [s in gold for s in sentences]))
    return out


def fit(data, steps=4000, rate=0.3, ridge=1e-3):
    flat = [(r, y) for rows, _, labels in data for r, y in zip(rows, labels)]
    w = [0.0] * len(flat[0][0])
    for _ in range(steps):
        g = [ridge * v for v in w]
        for row, y in flat:
            d = (probability(row, w) - y) / len(flat)
            g = [a + d * x for a, x in zip(g, row)]
        w = [a - rate * b for a, b in zip(w, g)]
    return w


def score(data, weights, threshold, verify):
    right = wrong = declined = missed = answerable = unanswerable = 0
    for rows, stated, labels in data:
        ps = sorted(((probability(r, weights), i) for i, r in enumerate(rows)), reverse=True)
        best = [(p, i) for p, i in ps[:2] if p >= threshold]
        if len(best) == 2 and best[1][0] < best[0][0] - 0.15:
            best = best[:1]
        picks = [i for _, i in best if stated[i] >= verify]
        if any(labels):
            answerable += 1
            right += bool(picks) and all(labels[i] for i in picks)
            missed += not picks
            wrong += bool(picks) and not all(labels[i] for i in picks)
        else:
            unanswerable += 1
            declined += not picks
    return {"answerable": answerable, "right": right, "wrong_quote": wrong, "wrongly_declined": missed,
            "unanswerable": unanswerable, "declined": declined}


def worth(s):
    return s["right"] + s["declined"] - 2 * s["wrong_quote"]      # a wrong quote costs most


def main() -> None:
    import os
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    from model.rust_encoder import MODELS, Ranker, Reader

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--web", type=Path, help="eval/web_find/results: fit on find-dev too, test on find-test")
    a = ap.parse_args()
    n = a.n
    reader, ranker, verifier = Reader(MODELS / "reader"), Ranker(MODELS / "ranker"), Ranker(VERIFIER)
    dev = table(make("dev", n, 1), reader, ranker, verifier)
    if a.web:   # real pages: repeated so that 48 of them weigh like the templates
        web = table(web_examples.make(a.web / "find-dev.jsonl"), reader, ranker, verifier)
        dev = dev + web * max(1, n // (2 * len(web)))
    weights = fit(dev)
    none = float("-inf")
    threshold = max((i / 100 for i in range(10, 96)), key=lambda t: worth(score(dev, weights, t, none)))
    verify = max((i / 4 for i in range(-32, 33)), key=lambda v: worth(score(dev, weights, threshold, v)))
    WEIGHTS.write_text(json.dumps({"weights": weights, "threshold": threshold, "verify": verify,
                                   "fit_on": f"dev {n}"}))
    test = table(make("test", n, 2), reader, ranker, verifier)
    print("threshold", threshold, "verify", verify)
    print("dev ", score(dev, weights, threshold, verify))
    print("TEST", score(test, weights, threshold, verify))
    if a.web:
        print("WEB dev ", score(web, weights, threshold, verify))
        print("WEB TEST", score(table(web_examples.make(a.web / "find-test.jsonl"), reader, ranker, verifier),
                                weights, threshold, verify))


if __name__ == "__main__":
    main()
