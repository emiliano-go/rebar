"""Hermetic gates for training/reader_eval.py.

Synthetic rows with known answers: ranks 1 and 2 are MRR 0.75, one exact and
one partial span fixes EM/F1, an abstention on an unanswerable row is correct
while one on an answerable row is not, and a frozen file that changed is
refused. No model, no archive, no LongMemEval.
"""

import contextlib
import io
import json
import os
import tempfile

import reader_eval as E

FAILS = []


def gate(name, ok, detail=None):
    print("  %-68s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps


RANKING = [
    {"qid": "a", "type": "fact", "gold": ["d1"], "ranked": ["d1", "d2", "d3"]},
    {"qid": "b", "type": "fact", "gold": ["d9"], "ranked": ["d2", "d9", "d3"]},
    {"qid": "c", "type": "multi", "gold": ["d4", "d5"], "ranked": ["d6", "d5", "d4"]},
]

SPANS = [
    {"qid": "a", "type": "fact", "gold": "tide clock", "pred": "tide clock",
     "score": 0.9, "abstain": 0},
    {"qid": "b", "type": "fact", "gold": "blue door", "pred": "blue",
     "score": 0.8, "abstain": 0},
    {"qid": "c", "type": "multi", "gold": "two", "pred": "", "score": 0.7,
     "abstain": 1},
    {"qid": "d", "type": "multi", "gold": "", "pred": "", "score": 0.6,
     "abstain": 1, "answerable": 0},
    {"qid": "e", "type": "fact", "gold": "red", "pred": "red", "score": 0.5,
     "abstain": 1},
]


def main():
    print("ranking")
    gate("first gold rank", E.first_gold_rank(["x", "g", "y"], ["g"]) == 2)
    gate("missing gold ranks past the list",
         E.first_gold_rank(["x", "y"], ["g"]) == 3)
    gate("gold is a set", E.first_gold_rank(["x", "g2"], ["g1", "g2"]) == 2)
    gate("mrr of ranks 1 and 2 is 0.75", close(E.mrr(RANKING[:2]), 0.75),
         E.mrr(RANKING[:2]))
    gate("mrr of three rows", close(E.mrr(RANKING), (1 + 0.5 + 0.5) / 3))
    gate("recall@1 counts only rank 1", close(E.recall_at_k(RANKING, 1), 1 / 3))
    gate("recall@2", close(E.recall_at_k(RANKING, 2), 1.0))
    gate("recall@3 is complete", close(E.recall_at_k(RANKING, 3), 1.0))
    gate("empty rows are zero", E.mrr([]) == 0.0 and E.recall_at_k([], 3) == 0.0)
    summary = E.ranking_summary(RANKING)
    gate("summary mrr", close(summary["mrr"], (1 + 0.5 + 0.5) / 3))
    gate("summary per type", set(summary["mrr_by_type"]) == {"fact", "multi"})
    gate("summary gold rank", close(summary["mean_gold_rank"], (1 + 2 + 2) / 3))

    print("spans")
    gate("exact match ignores case and space", E.exact_match(" Tide  Clock ", "tide clock") == 1)
    gate("exact match rejects a substring", E.exact_match("blue", "blue door") == 0)
    gate("f1 exact", close(E.f1("a b", "a b"), 1.0))
    gate("f1 half", close(E.f1("blue", "blue door"), 2 * 1.0 * 0.5 / 1.5))
    gate("f1 disjoint", E.f1("x", "y") == 0.0)
    gate("f1 empty both", E.f1("", "") == 1.0)
    gate("wilson brackets the mean", 0.0 <= E.wilson(5, 10)[0] < 0.5 < E.wilson(5, 10)[1] <= 1.0)
    gate("wilson empty is uninformative", E.wilson(0, 0) == (0.0, 1.0))

    print("abstention")
    curve = E.risk_coverage([
        {"score": 0.9, "correct": 1, "answered": 1},
        {"score": 0.8, "correct": 0, "answered": 1},
        {"score": 0.7, "correct": 1, "answered": 1},
    ])
    gate("curve sorted by confidence",
         [round(p["threshold"], 1) for p in curve["curve"]] == [0.9, 0.8, 0.7])
    gate("curve precision sequence",
         [round(p["precision"], 3) for p in curve["curve"]] == [1.0, 0.5, 0.667])
    gate("curve auc", close(curve["auc"], (1 + 0.5 + 2 / 3) / 3))
    gate("abstained rows leave the curve",
         len(E.risk_coverage([{"score": 0.9, "correct": 1, "answered": 0}])["curve"]) == 0)
    gate("max coverage at precision", close(
        E.max_coverage_at_precision([
            {"score": 0.9, "correct": 1, "answered": 1},
            {"score": 0.8, "correct": 0, "answered": 1},
        ], 0.9), 0.5))

    spans = E.span_summary(SPANS)
    gate("span n", spans["n"] == len(SPANS))
    gate("coverage counts answered rows only",
         spans["coverage"] == 2 / 5, spans["coverage"])
    gate("abstention is judged per row, so two of five are right",
         spans["accuracy"] == 2 / 5, spans["accuracy"])
    gate("answered em ignores abstentions", close(spans["answered_em"], 0.5))
    gate("answered f1", close(spans["answered_f1"], (1 + E.f1("blue", "blue door")) / 2))
    gate("accuracy interval brackets", spans["accuracy_ci"][0] <= spans["accuracy"]
         <= spans["accuracy_ci"][1])
    gate("span per type", set(E.by_type(SPANS, E.span_summary)) == {"fact", "multi"})
    gate("span correct: abstain on unanswerable",
         E.span_correct({"abstain": 1, "answerable": 0}) == 1)
    gate("span correct: abstain on answerable",
         E.span_correct({"abstain": 1, "answerable": 1}) == 0)

    print("frozen eval")
    tmp = tempfile.mkdtemp(prefix="reader_eval_test_")
    path = os.path.join(tmp, "eval.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for row in RANKING:
            handle.write(json.dumps(row) + "\n")
    digest = E.freeze(path)
    gate("digest is sha256", len(digest) == 64)
    gate("same file loads", len(E.load_frozen(path, digest)) == len(RANKING))
    gate("changed file refused", raises(lambda: E.load_frozen(
        path, "0" * 64), ValueError))
    sidecar = os.path.join(tmp, "eval.sha256")
    E.freeze(path, sidecar)
    gate("sidecar written", open(sidecar).read().strip() == digest)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"qid": "late"}) + "\n")
    gate("appended row is caught", raises(lambda: E.load_frozen(path, digest), ValueError))

    print("cli")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = E.main(["--freeze", path])
    gate("freeze command exits 0", code == 0)
    gate("freeze prints the digest", E.digest_bytes(open(path, "rb").read()) in buf.getvalue())
    with contextlib.redirect_stdout(io.StringIO()):
        code = E.main(["--rankings", path])
    gate("ranking command exits 0", code == 0)

    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_eval gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
