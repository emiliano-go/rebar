"""Replay the reader stage over a finished LongMemEval run, paired.

A full-500 run costs about 22 minutes; most reader policies can be judged
without running the harness again, because the result of every case already
carries the evidence, the fused candidates and the answer. This tool loads one
``results.json``, applies a policy offline, and reports the paired delta:

    changed   cases whose answer the policy would alter
    gained    wrong before, right after
    lost      right before, wrong after        <- the gate
    net       gained - lost

The gate is the research rule: a policy may be enabled only with zero net
loss on heldout cases. ``--gate`` exits 2 when a policy loses even one correct
answer, so a negative result is a failed command, not a paragraph.

Modes:

    --verify --policy conservative|strict   the deterministic verifier
    --rerank                               the learned reader over candidates
                                           (needs REBAR_ORGAN_BIN and
                                           REBAR_READER_MODEL)

Run:
  python3 tool_system/reader_replay.py RESULTS --verify --policy strict
  REBAR_ORGAN_BIN=... REBAR_READER_MODEL=... \\
      python3 tool_system/reader_replay.py RESULTS --rerank --margin 0.2
"""

import argparse
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_verifier as V  # noqa: E402

_WORD = re.compile(r"\w+", re.UNICODE)


def normalise(text):
    return " ".join(_WORD.findall(str(text or "").lower()))


def em(pred, gold):
    return int(normalise(pred) == normalise(gold))


def f1(pred, gold):
    want = normalise(gold).split()
    got = normalise(pred).split()
    if not want or not got:
        return 0.0
    common = 0
    pool = list(want)
    for word in got:
        if word in pool:
            pool.remove(word)
            common += 1
    if not common:
        return 0.0
    precision = common / len(got)
    recall = common / len(want)
    return 2 * precision * recall / (precision + recall)


def is_refusal(text):
    low = str(text or "").lower()
    return any(cue in low for cue in (
        "don't know", "do not know", "not sure", "no information",
        "cannot answer", "can't answer", "not mentioned", "no record",
        "i couldn't find", "i could not find", "unanswerable"))


def heldout(qid, share=5):
    """The same stable split the harness uses: sha1(qid) % share == 0."""
    import hashlib
    digest = hashlib.sha1(str(qid).encode("utf-8")).hexdigest()
    return int(digest, 16) % share == 0


def load_rows(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data["rows"] if isinstance(data, dict) else data


def replay_verify(rows, policy, threshold):
    """Apply the verifier to every row; returns paired counters and samples."""
    gained, lost, changed, samples = [], [], [], []
    confidences = []
    for row in rows:
        result = row.get("result") or {}
        fields = V.result_fields(result)
        answer = row.get("pred") or fields["answer"]
        if not answer:
            continue
        verdict = V.verify_answer(
            row.get("question", ""), answer, fields["evidence"],
            row.get("question_date"), fields["candidates"],
            threshold=threshold, policy=policy)
        confidences.append((verdict.confidence, bool(row.get("correct"))))
        if verdict.decision == "answer":
            continue
        new = verdict.answer if verdict.decision == "retry" else ""
        changed.append(row)
        before, after = bool(row.get("correct")), em(new, row.get("gold"))
        if row.get("abst"):
            # An unanswerable case is correct when the system abstains.
            before, after = bool(not answer), bool(not new)
        if after and not before:
            gained.append(row)
        elif before and not after:
            lost.append(row)
            samples.append({"qid": row.get("qid"), "type": row.get("type"),
                            "before": answer[:120], "after": new[:120],
                            "gold": str(row.get("gold"))[:120],
                            "decision": verdict.decision})
    return {"changed": len(changed), "gained": len(gained),
            "lost": len(lost), "net": len(gained) - len(lost),
            "lost_samples": samples[:5],
            "calibration": V.calibrate(
                [{"confidence": c, "correct": ok} for c, ok in confidences])}


def replay_rerank(rows, margin):
    """Apply the staged rerank to every row; the same paired counters."""
    import reader_stage
    gained, lost, changed, samples = [], [], [], []
    for row in rows:
        result = copy.deepcopy(row.get("result") or {})
        if not (result.get("fused_answer") or {}).get("candidates"):
            continue
        record = reader_stage.rerank(result, row.get("question", ""),
                                     row.get("question_date"))
        if not record.get("applied"):
            continue
        new = str(result.get("value") or "")
        old = str((row.get("result") or {}).get("value") or "")
        changed.append(row)
        before, after = bool(row.get("correct")), em(new, row.get("gold"))
        if after and not before:
            gained.append(row)
        elif before and not after:
            lost.append(row)
            samples.append({"qid": row.get("qid"), "type": row.get("type"),
                            "before": old[:120], "after": new[:120],
                            "gold": str(row.get("gold"))[:120]})
    return {"changed": len(changed), "gained": len(gained),
            "lost": len(lost), "net": len(gained) - len(lost),
            "lost_samples": samples[:5]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--policy", default="conservative",
                    choices=("conservative", "strict"))
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--split", default="all",
                    choices=("all", "heldout", "dev"))
    ap.add_argument("--gate", action="store_true",
                    help="exit 2 when a policy loses a correct answer")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if not args.verify and not args.rerank:
        ap.error("choose --verify or --rerank")

    rows = load_rows(args.results)
    if args.split != "all":
        rows = [row for row in rows
                if heldout(row.get("base_qid") or row.get("qid"))
                == (args.split == "heldout")]
    report = {"results": args.results, "split": args.split, "rows": len(rows)}
    if args.verify:
        report["verify"] = replay_verify(rows, args.policy, args.threshold)
    if args.rerank:
        os.environ.setdefault("REBAR_READER_RERANK_MARGIN", str(args.margin))
        report["rerank"] = replay_rerank(rows, args.margin)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
    losses = [block.get("lost", 0) for block in
              (report.get("verify"), report.get("rerank")) if block]
    if args.gate and any(losses):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
