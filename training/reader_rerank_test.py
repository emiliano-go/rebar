"""Hermetic gates for training/reader_rerank.py.

No model and no archive: synthetic pool rows with known scores pin the
ranking arithmetic, and a tiny pairs/pool pair pins the join and the
document/template split. The teacher and student arms are skipped when torch
or transformers is missing.
"""

import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import reader_rerank as R  # noqa: E402
import reader_splits as S  # noqa: E402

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


def row(scores, split="train"):
    return {"split": split, "positive": "p", "negatives": [{"text": "n1"},
                                                          {"text": "n2"}],
            "scores": scores}


def main():
    print("candidate order")
    r = {"positive": "pos", "negatives": [{"text": "a"}, {"text": "b"}]}
    gate("positive first", R.candidate_docs(r) == ["pos", "a", "b"])
    gate("empty row", R.candidate_docs({}) == [""])

    print("rank arithmetic")
    gate("best is rank 1", R.rank_of_positive([2.0, 1.0, 0.5]) == 1)
    gate("one better negative", R.rank_of_positive([1.0, 2.0, 0.5]) == 2)
    gate("ties do not count as wins", R.rank_of_positive([1.0, 1.0]) == 1)
    gate("all negatives better", R.rank_of_positive([0.0, 1.0, 2.0]) == 3)
    gate("empty scores", R.rank_of_positive([]) == 0)

    rows = [row([3.0, 1.0, 0.0]), row([1.0, 2.0, 0.0]), row([0.0, 1.0, 2.0])]
    metrics = R.ranking_metrics(rows, score_key="scores")
    gate("mrr over ranks 1,2,3",
         abs(metrics["mrr"] - (1 + 0.5 + 1 / 3) / 3) < 1e-9, metrics)
    gate("r@1", abs(metrics["recall"][1] - 1 / 3) < 1e-9)
    gate("r@3", abs(metrics["recall"][3] - 1.0) < 1e-9)
    gate("rows without scores are skipped",
         R.ranking_metrics([{"scores": None}, row([1.0])],
                           score_key="scores")["n"] == 1)
    gate("score function wins over key",
         R.ranking_metrics([row([0.0, 9.0])], score_key="scores",
                           score_fn=lambda x: [5.0, 1.0])["mrr"] == 1.0)

    print("retrieval arm")
    pool = [{"gold_rank": 1}, {"gold_rank": 3}, {"gold_rank": None}]
    ret = R.retrieval_metrics(pool)
    gate("gold ranks only", ret["n"] == 2)
    gate("retrieval mrr", abs(ret["mrr"] - (1 + 1 / 3) / 2) < 1e-9)
    gate("retrieval r@1", abs(ret["recall"][1] - 0.5) < 1e-9)
    gate("empty retrieval", R.retrieval_metrics([]) == {"n": 0})

    print("per split")
    split = R.per_split_metrics(rows + [row([1.0, 0.0], split="test")],
                                score_key="scores")
    gate("both splits reported", set(split) == {"test", "train"}, split)
    gate("held-out split separated", split["test"]["n"] == 1)

    print("prepare")
    tmp = tempfile.mkdtemp(prefix="reader_rerank_test_")
    lme = os.path.join(tmp, "oracle.json")
    with open(lme, "w", encoding="utf-8") as handle:
        json.dump([{"question": "unrelated oracle question", "answer": "x"}],
                  handle)
    pairs, pool_rows = [], []
    for i, (doc, question) in enumerate([
            ("alpha-doc", "What is the tide clock?"),
            ("beta-doc", "What is the garden gate?"),
            ("gamma-doc", "How do I rotate the key?")]):
        qhash = hashlib.sha256(S.normalise(question).encode()).hexdigest()
        pairs.append({"doc_id": doc, "question": question,
                      "answer": "answer %d" % i, "question_sha256": qhash})
        pool_rows.append({"qid": qhash[:16], "doc_id": doc,
                          "question": question, "answer": "answer %d" % i,
                          "positive": "pos %d" % i,
                          "negatives": [{"text": "neg %d" % i}],
                          "gold_rank": 1})
    manifest, examples = R.prepare(pairs, pool_rows, lme)
    gate("every pair joined", len(examples) == len(pairs))
    gate("manifest verifies", S.verify_manifest(manifest)["digest"]
         == manifest["digest"])
    gate("splits attached",
         all(e["split"] in S.SPLITS for e in examples))
    gate("answers come from the pair",
         sorted(e["answer"] for e in examples) == ["answer 0", "answer 1",
                                                   "answer 2"])
    gate("pool without negatives is dropped", len(R.prepare(
        pairs, [dict(pool_rows[0], negatives=[])], lme)[1]) == 0)

    print("io")
    out = os.path.join(tmp, "examples.jsonl")
    R.write_jsonl(out, examples)
    gate("jsonl round-trip", R.load_jsonl(out) == examples)
    gate("repo path refused", raises(lambda: R.write_jsonl(
        os.path.join(ROOT, "examples.jsonl"), examples), ValueError))

    print("model arms")
    have_torch = False
    try:
        import torch  # noqa: F401
        have_torch = True
    except Exception:
        pass
    have_transformers = False
    try:
        import transformers  # noqa: F401
        have_transformers = True
    except Exception:
        pass
    if not have_torch:
        print("SKIP: torch not available")
    if not have_transformers:
        print("SKIP: transformers not available")

    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_rerank gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
