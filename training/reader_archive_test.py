"""Hermetic gates for training/reader_archive.py.

Builds a throwaway rebar-organ archive from synthetic markdown (never the
owner's archive) and checks the extractor and the verifier end to end:
fenced code is not prose, a heading block yields a question, definitions and
key/value lines are read, an explicit Q/A block wins, a LongMemEval-shaped
question is refused, an exact duplicate is refused, a question with no
retrieval support is refused, and owner-derived output may not be written
inside a git worktree.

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

import reader_archive as A  # noqa: E402
import reader_splits as S  # noqa: E402

BIN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")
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


DOCS = {
    "tide-clock.md": (
        "# Tide Clock\n\n"
        "## What is a tide clock?\n\n"
        "A tide clock shows the water level twice a day.\n\n"
        "## Install\n\n"
        "1. Run the installer.\n\n"
        "The installer copies the binary into the user directory.\n"),
    "faq.md": (
        "# FAQ\n\n"
        "Q: How often should I rotate the key?\n"
        "A: Rotate the key every ninety days.\n"),
    "code.md": (
        "# Code\n\n"
        "## Sample\n\n"
        "```python\n"
        "The answer is not prose: it is a code line.\n"
        "```\n"),
    "widget-a.md": (
        "# Widget A\n\n## What is a widget?\n\nA widget is a small gadget.\n"),
    "widget-b.md": (
        "# Widget B\n\n## What is a widget?\n\nA widget is a small gadget.\n"),
    "launch.md": (
        "# Launch\n\n## What is the launch code?\n\nThe launch code is blue falcon.\n"),
    "unsupported.md": (
        "# Unsupported\n\n## Zebra Quokka\n\n"
        "The zorblatt frobnicates the quokkameter.\n"),
}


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

    root = tempfile.mkdtemp(prefix="reader_archive_test_")
    archive = build_archive(root)
    organ = RustOrgan(BIN, archive)

    print("extractor")
    seg = {"doc_id": "d", "version": 1, "section": "s", "text":
           "## What is a tide clock?\n\nA tide clock shows the water level.\n"}
    got = A.candidates(seg)
    gate("heading ending in ? is kept verbatim",
         got and got[0][0] == "What is a tide clock?", got)
    seg = {"doc_id": "d", "version": 1, "section": "s", "text":
           "## Install\n\n```bash\nfake install line here\n```\n\n"
           "The installer copies the binary.\n"}
    got = A.candidates(seg)
    gate("code fence is not an answer",
         got and got[0][1] == "The installer copies the binary.", got)
    gate("imperative heading becomes how-do-I",
         got and got[0][0] == "How do I install?", got)
    seg = {"doc_id": "d", "version": 1, "section": "s", "text":
           "A widget is a small gadget.\n\nOwner: Emiliano Gonzalez\n"}
    patterns = {c[2] for c in A.candidates(seg)}
    gate("definition pattern", "definition" in patterns, patterns)
    gate("key/value pattern", "keyvalue" in patterns, patterns)
    seg = {"doc_id": "d", "version": 1, "section": "s", "text":
           "## FAQ\n\nQ: Where is the key?\nA: In the blue drawer.\n"}
    got = A.candidates(seg)
    gate("explicit Q/A wins", got and got[0][2] == "qa", got)
    gate("generic heading refused", A._heading_question("Next") is None)
    gate("short answer refused", not A._acceptable_answer("ok"))
    gate("codey answer refused", not A._acceptable_answer("x = {a: 1}"))
    gate("question needs words", not A._question_ok("?"))

    print("verifier")
    oracle = os.path.join(root, "oracle.json")
    with open(oracle, "w", encoding="utf-8") as handle:
        json.dump([{"question": "What is the launch code?",
                    "answer": "blue falcon"}], handle)
    leak = S.LeakIndex.from_lme(oracle)
    deduper = A.Deduper()
    segment = {"doc_id": "tide-clock", "version": 1, "section": "s",
               "text": "## What is a tide clock?\n\n"
                       "A tide clock shows the water level twice a day.\n"}
    verdict, pair = A.verify(("What is a tide clock?", "A tide clock shows "
                              "the water level twice a day.", "heading"),
                             segment, organ, leak, deduper)
    gate("round-trip hit keeps the pair", pair is not None, verdict)
    gate("round-trip rank recorded", pair and pair["roundtrip_rank"] >= 1, verdict)
    gate("pair carries hashes",
         pair and len(pair["question_sha256"]) == 64
         and len(pair["answer_sha256"]) == 64)
    verdict, pair = A.verify(("What is a tide clock?", "A tide clock shows "
                              "the water level twice a day.", "heading"),
                             segment, organ, leak, deduper)
    gate("exact duplicate refused", pair is None
         and verdict["reason"] == "duplicate_exact", verdict)
    verdict, pair = A.verify(("What is a widget?", "A widget is a small gadget.",
                              "heading"),
                             {"doc_id": "widget-a", "version": 1,
                              "section": "s", "text":
                              "## What is a widget?\n\nA widget is a small gadget.\n"},
                             organ, leak, deduper)
    gate("second widget kept", pair is not None, verdict)
    verdict, pair = A.verify(("What is a widget, really?",
                              "A widget is a small gadget.", "heading"),
                             {"doc_id": "widget-b", "version": 1,
                              "section": "s", "text":
                              "## What is a widget, really?\n\n"
                              "A widget is a small gadget.\n"},
                             organ, leak, deduper)
    gate("near duplicate refused", pair is None
         and verdict["reason"] == "duplicate_near", verdict)
    verdict, pair = A.verify(("What is the launch code?",
                              "The launch code is blue falcon.", "heading"),
                             {"doc_id": "launch", "version": 1, "section": "s",
                              "text": "## What is the launch code?\n\n"
                                      "The launch code is blue falcon.\n"},
                             organ, leak, deduper)
    gate("LongMemEval leak refused", pair is None
         and (verdict["reason"] or "").startswith("lme_leak"), verdict)
    verdict, pair = A.verify(("How often should I rotate the key?",
                              "Rotate the key every ninety days.",
                              "heading"),
                             {"doc_id": "unsupported", "version": 1,
                              "section": "s", "text":
                              "## Rotate\n\nRotate the key every ninety days.\n"},
                             organ, leak, deduper, roundtrip_k=1)
    gate("unsupported question refused", pair is None
         and verdict["reason"] == "roundtrip_miss", verdict)
    verdict, pair = A.verify(("What is a ghost?",
                              "A phantom is elsewhere entirely.", "heading"),
                             {"doc_id": "tide-clock", "version": 1,
                              "section": "s", "text": "## What is a ghost?\n\n"
                              "A ghost is not here.\n"},
                             organ, leak, deduper)
    gate("answer outside the section refused", pair is None
         and verdict["reason"] == "answer_not_in_context", verdict)

    print("mine")
    pairs, stats = A.mine(organ, leak)
    organ.close()
    gate("kept at least three patterns",
         stats["kept"] >= 3 and len({p["pattern"] for p in pairs}) >= 2, stats)
    gate("duplicate reasons counted", stats["reasons"].get("duplicate_exact", 0) >= 1,
         stats["reasons"])
    gate("leak reason counted",
         any(k.startswith("lme_leak") for k in stats["reasons"]), stats["reasons"])
    gate("candidates are bounded by sections",
         stats["sections"] >= stats["kept"])
    gate("code sample never mined",
         all("not prose" not in p["answer"] for p in pairs))

    print("audit and privacy")
    sample = A.audit_sample(pairs, every=2)
    gate("audit sample is deterministic",
         [p["question"] for p in sample]
         == [p["question"] for p in A.audit_sample(pairs, every=2)])
    checks = A.audit_checks(sample)
    gate("audit checks answer grounding",
         checks["answer_in_context"] == checks["n"], checks)
    out = os.path.join(root, "pairs.jsonl")
    A.write_pairs(out, pairs)
    gate("pairs written outside the repo", os.path.exists(out)
         and len(A.load_pairs(out)) == len(pairs))
    gate("repo path refused", raises(lambda: A.assert_local(ROOT), ValueError))
    gate("worktree path refused", raises(lambda: A.write_pairs(
        os.path.join(ROOT, "pairs.jsonl"), pairs), ValueError))
    gate("scratch path allowed", A.assert_local(root) == root)

    if FAILS:
        print("FAILED: %d gates: %s" % (len(FAILS), FAILS))
        return 1
    print("all reader_archive gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
