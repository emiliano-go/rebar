"""Hermetic gates for training/reader_hardneg.py.

Builds a throwaway rebar-organ archive from synthetic markdown and checks
that retrieval negatives come from other documents, that a passage carrying
the answer is never a negative, that the gold rank is recorded before any
reranking, that a same-document section can be a negative, and that the pool
cannot be written inside a git worktree.

Needs the rebar-organ binary; says SKIP and exits 0 when it is not built.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import reader_hardneg as H  # noqa: E402

BIN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")
FAILS = []

DOCS = {
    "tide.md": (
        "# Tide\n\n## What is a tide clock?\n\n"
        "A tide clock shows the water level twice a day.\n\n"
        "## Moon\n\nThe moon drives the tide and the clock follows it.\n"),
    "widget.md": (
        "# Widget\n\n## What is a widget?\n\n"
        "A widget is a small gadget used in the tide clock assembly.\n"),
    "unrelated.md": (
        "# Garden\n\n## Compost\n\n"
        "Turn the compost heap every week in the dry season.\n"),
}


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


def build_archive(root):
    archive = os.path.join(root, "organ")
    subprocess.run([BIN, "init", archive], check=True, capture_output=True)
    for name, text in DOCS.items():
        path = os.path.join(root, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        subprocess.run([BIN, "ingest", archive, path], check=True,
                       capture_output=True)
    return archive


def main():
    if not os.path.exists(BIN):
        print("SKIP: rebar-organ binary not built at %s" % BIN)
        return 0
    from organ.consumer.rust_organ import RustOrgan

    print("helpers")
    gate("answer match ignores case and space",
         H.answer_in("The TIDE   clock", "tide clock"))
    gate("answer absence", not H.answer_in("a garden", "tide clock"))
    pair = {"question_sha256": "a" * 64}
    gate("qid is a stable prefix", H.qid(pair) == "a" * 16)
    gate("qid of a hashless pair", H.qid({}) == "")

    root = tempfile.mkdtemp(prefix="reader_hardneg_test_")
    archive = build_archive(root)
    organ = RustOrgan(BIN, archive)
    pairs = [{
        "doc_id": "tide", "question": "What is a tide clock?",
        "answer": "A tide clock shows the water level twice a day.",
        "question_sha256": "b" * 64,
        "positive": "## What is a tide clock?\n\n"
                    "A tide clock shows the water level twice a day.\n",
    }, {
        "doc_id": "widget", "question": "What is a widget?",
        "answer": "A widget is a small gadget used in the tide clock assembly.",
        "question_sha256": "c" * 64,
        "positive": "## What is a widget?\n\n"
                    "A widget is a small gadget used in the tide clock assembly.\n",
    }]
    rows, stats = H.build_pool(pairs, organ, pool_k=10, keep=4, same_doc=1)
    organ.close()

    print("pool")
    gate("one row per pair", len(rows) == len(pairs))
    gate("qid carried", [r["qid"] for r in rows] == ["b" * 16, "c" * 16])
    gate("gold rank recorded before reranking",
         rows[0]["gold_rank"] is not None, rows[0]["gold_rank"])
    gate("gold recall counted", stats["gold_in_topk"] >= 1, stats)
    negatives = [n for row in rows for n in row["negatives"]]
    gate("negatives exist", len(negatives) >= 2, stats)
    gate("retrieval negatives never come from the gold document",
         all(n["doc_id"] != row["doc_id"] for row in rows
             for n in row["negatives"] if n["source"] == "retrieval"))
    gate("same-document negatives do come from it",
         all(n["doc_id"] == row["doc_id"] for row in rows
             for n in row["negatives"] if n["source"] == "same_doc"))
    gate("no negative contains the answer",
         all(not H.answer_in(n["text"], row["answer"])
             for row in rows for n in row["negatives"]))
    gate("retrieval negatives labelled",
         any(n["source"] == "retrieval" for n in negatives), stats["by_source"])
    gate("same-document negative labelled",
         any(n["source"] == "same_doc" for n in negatives), stats["by_source"])
    gate("negative text carried",
         all(n["text"] for n in negatives))
    gate("mean negatives reported", stats["mean_negatives"] > 0)

    print("privacy")
    out = os.path.join(root, "pool.jsonl")
    H.write_pool(out, rows)
    gate("pool round-trips outside the repo",
         len(H.load_pool(out)) == len(rows))
    gate("repo path refused", raises(lambda: H.write_pool(
        os.path.join(ROOT, "pool.jsonl"), rows), ValueError))

    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_hardneg gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
