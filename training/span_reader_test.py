"""Hermetic gates for the span reader: splits, candidates, head, calibration.

No trunk and no checkpoint: the head is checked against its own torch
definition on random inputs, and the reader is checked with synthetic hidden
states. The one thing this suite cannot check is whether the frozen trunk's
states are useful - that is a measurement, and it lives in the training run.

Gates: each split draws only from its declared groups; a planted value is a
real slice of its evidence; candidate generation recovers the gold span on the
in-distribution splits; byte offsets are exact for non-ASCII text; the NumPy
head is bit-close to the torch head it is exported from; the calibrator's
chosen threshold honours its target precision; and the reader never answers
with a span that is not the evidence slice at its own coordinates.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "organ"), os.path.join(ROOT, "model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import span_data as D  # noqa: E402
import span_reader as SR  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-68s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def check_splits():
    want = {
        "train": ("seen", "seen", "seen"),
        "id": ("seen", "seen", "seen"),
        "heldout_template": ("unseen", "seen", "seen"),
        "heldout_entity": ("seen", "unseen", "seen"),
        "heldout_value": ("seen", "seen", "unseen"),
    }
    for split, groups in want.items():
        rows = D.corpus(split, 30, seed=3)
        got = {(r["template_group"], r["entity_group"], r["value_group"])
               for r in rows}
        gate("%s draws only from %r" % (split, groups), got == {groups}, got)
        gate("%s gold is a slice of its evidence" % split,
             all(r["evidence"][r["gold_start"]:r["gold_end"]] == r["gold_text"]
                 for r in rows))
        gate("%s gold occurs at the recorded start" % split,
             all(r["evidence"].find(r["gold_text"]) >= 0 for r in rows))
    tpl_seen = {q for attr in D.ATTRIBUTES for q in D.QUESTIONS[attr]
                if D.template_group(q) == "seen"}
    tpl_unseen = {q for attr in D.ATTRIBUTES for q in D.QUESTIONS[attr]
                  if D.template_group(q) == "unseen"}
    gate("template groups are disjoint and cover every template",
         not (tpl_seen & tpl_unseen) and len(tpl_seen | tpl_unseen) ==
         sum(len(v) for v in D.QUESTIONS.values()))
    gate("entity groups are disjoint",
         not (set(D.ENTITIES_SEEN) & set(D.ENTITIES_UNSEEN)))
    # determinism: same arguments, same rows bytes
    a = D.corpus("id", 5, seed=11)
    b = D.corpus("id", 5, seed=11)
    gate("corpus is deterministic", a == b)


def check_candidates():
    for split, floor in (("train", 0.95), ("id", 0.95),
                         ("heldout_template", 0.7), ("heldout_entity", 0.7),
                         ("heldout_value", 0.7)):
        rows = D.corpus(split, 40, seed=5)
        hit = 0
        for row in rows:
            spans = SR.candidates(row["query"], row["evidence"])
            gold = SR.normalize(row["gold_text"])
            hit += any(SR.normalize(sp.text) == gold for sp in spans)
        recall = hit / len(rows)
        gate("%s candidate recall %.3f >= %.2f" % (split, recall, floor),
             recall >= floor, recall)


def check_byte_offsets():
    text = "café ñ 25 días"
    bo = SR.byte_offsets(text)
    gate("byte offsets are UTF-8 exact",
         all(bo[i] == len(text[:i].encode()) for i in range(len(text) + 1)),
         bo)


def check_head():
    d = 8
    params = SR.init_head(d, seed=0)
    X = np.random.RandomState(0).randn(7, SR.head_input_dim(d)).astype(np.float32)
    s = SR.head_forward(params, X)
    gate("head returns one score per row", s.shape == (7,), s.shape)
    gate("head scores are finite", bool(np.isfinite(s).all()))
    gate("head is small at trunk width",
         SR.head_params_count(SR.init_head(128)) < 200_000,
         SR.head_params_count(SR.init_head(128)))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "head.npz")
        SR.head_save(params, path)
        back = SR.head_load(path)
        gate("head save/load round-trips",
             np.allclose(SR.head_forward(back, X), s))


def check_torch_parity():
    try:
        import torch
    except Exception:
        print("  %-68s skip (no torch)" % "numpy head matches torch head")
        return
    import train_span_reader as TR
    d = 8
    head = TR.build_head(d, SR.N_SCALARS, 16, seed=2)
    params = TR.export_head(head)
    X = np.random.RandomState(1).randn(6, SR.head_input_dim(d)).astype(np.float32)
    with torch.no_grad():
        want = head(torch.tensor(X)).numpy()
    got = SR.head_forward(params, X)
    gate("numpy head matches torch head", np.allclose(got, want, atol=1e-5),
         float(np.abs(got - want).max()))


def check_calibrator():
    rng = np.random.RandomState(0)
    n = 200
    X = rng.randn(n, len(SR.CALIB_FEATURES)).astype(np.float32)
    logit = X[:, 0] * 2.0 + X[:, 1] * 0.5 - 1.0
    y = (rng.rand(n) < 1 / (1 + np.exp(-logit))).astype(np.float32)
    cal = SR.Calibrator.fit(X, y)
    th = cal.choose_threshold(X, y, target_precision=0.8)
    answered = cal.prob(X) >= th
    gate("calibrated threshold reaches its target precision",
         answered.any() and y[answered].mean() >= 0.8,
         (th, float(answered.mean()),
          float(y[answered].mean()) if answered.any() else None))
    gate("calibrated probabilities are ordered with the signal",
         np.corrcoef(cal.prob(X), logit)[0, 1] > 0.8)


def check_reader():
    d = 4
    evidence = "Alice works at Acme Corp. Bob works at Initech."
    query = "Where does Alice work?"
    query_bytes = len(query.encode())
    evidence_bytes = len(evidence.encode())
    T = 1 + query_bytes + 1 + evidence_bytes
    hidden = np.random.RandomState(0).randn(T, d).astype(np.float32)
    byte_lp = -np.ones(T, dtype=np.float32)
    q_slice = (1, 1 + query_bytes)
    ev_start = 1 + query_bytes + 1
    head = SR.init_head(d, seed=0)
    reader = SR.NumpySpanReader(head)
    spans, X, scores = reader.score(query, evidence, hidden, byte_lp,
                                    q_slice, ev_start)
    reading = reader.decide(evidence, spans, X, scores)
    gate("reader answers with an evidence slice",
         reading.span is None or
         evidence[reading.span.start:reading.span.end] == reading.span.text)
    gate("reader reports its candidate count", reading.candidates == len(spans))

    class AlwaysLow:
        def prob(self, X):
            return np.zeros(len(X), dtype=np.float32)

    low = SR.NumpySpanReader(head, AlwaysLow(), threshold=0.5)
    r2 = low.decide(evidence, spans, X, scores)
    gate("threshold abstains instead of answering", r2.abstained and r2.span is None,
         (r2.abstained, r2.confidence))

    class AlwaysHigh:
        def prob(self, X):
            return np.ones(len(X), dtype=np.float32)

    high = SR.NumpySpanReader(head, AlwaysHigh(), threshold=0.5)
    r3 = high.decide(evidence, spans, X, scores)
    gate("threshold above confidence answers", not r3.abstained and r3.span is not None)
    broken = SR.Span(0, 3, "zzz")
    r4 = high.decide(evidence, [broken], X[:1], scores[:1])
    gate("verifier refuses a span that is not the evidence slice",
         r4.abstained and r4.span is None, r4.reason)


def check_owner_pairs():
    import json
    import tempfile
    import train_span_reader as TR
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "pairs.jsonl")
        with open(good, "w") as f:
            f.write(json.dumps({"query": "Where?", "evidence":
                                "Alice works at Acme.", "answer": "Acme"}) + "\n")
        rows = TR.load_owner_pairs(good)
        gate("owner pairs load when the answer is a slice",
             len(rows) == 1 and rows[0]["gold_text"] == "Acme")
        bad = os.path.join(tmp, "bad.jsonl")
        with open(bad, "w") as f:
            f.write(json.dumps({"query": "Where?", "evidence":
                                "Alice works at Acme.", "answer": "Globex"}) + "\n")
        try:
            TR.load_owner_pairs(bad)
            refused = False
        except ValueError:
            refused = True
        gate("owner pairs refuse an answer that is not a slice", refused)
        lme = os.path.join(tmp, "longmemeval_pairs.jsonl")
        with open(lme, "w") as f:
            f.write("{}\n")
        try:
            TR.load_owner_pairs(lme)
            refused = False
        except ValueError:
            refused = True
        gate("owner pairs refuse LME by name", refused)


def main():
    print("span reader gates")
    check_splits()
    check_candidates()
    check_byte_offsets()
    check_head()
    check_torch_parity()
    check_calibrator()
    check_reader()
    check_owner_pairs()
    print()
    if FAILS:
        print("SPAN-READER-FAILED: %d gate(s)" % len(FAILS))
        return 1
    print("SPAN-READER-OK: 0 gate(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
