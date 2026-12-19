"""Optional reader stage: rerank the fused candidates, then verify the answer.

Two independently gated steps run after the engine has produced a result and
before the harness reads it:

    rerank  the learned reader scores every candidate the fused answer
            already carries, and replaces the answer only when the best
            candidate beats the current one by a margin;
    verify  the deterministic verifier of `reader_verifier` checks the final
            answer against the evidence and can accept, retry or abstain.

Both are off by default. The flags are read once per call, so a run is
reproducible from its environment:

    REBAR_READER_STAGE=1             enable the stage at all
    REBAR_READER_RERANK=1           enable the rerank step (needs a model)
    REBAR_READER_MODEL=/path.bin    the reader artifact
    REBAR_ORGAN_BIN=/path/organ     the rebar-organ binary
    REBAR_READER_RERANK_MARGIN=0.05 minimum score gain to replace an answer
    REBAR_READER_VERIFIER=1         enable the verifier step
    REBAR_READER_VERIFIER_THRESHOLD=0.0  calibrated confidence threshold
                                    (0 disables the confidence gate: the
                                    replay found no discriminating threshold)

The rerank step shells out to ``rebar-organ reader-rerank``: one bounded,
stateless JSON request per case. The Rust side is the serving authority for
the model, so the Python and Rust feature definitions cannot drift here.
"""

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_verifier as V  # noqa: E402

TRUTHY = ("1", "true", "yes", "on")


def _flag(name, default="0"):
    return os.environ.get(name, default).strip().lower() in TRUTHY


def enabled():
    return _flag("REBAR_READER_STAGE")


def rerank_enabled():
    return enabled() and _flag("REBAR_READER_RERANK")


def verify_enabled():
    return enabled() and _flag("REBAR_READER_VERIFIER")


def threshold():
    try:
        return float(os.environ.get("REBAR_READER_VERIFIER_THRESHOLD", "0.0"))
    except ValueError:
        return 0.0


def margin():
    try:
        return float(os.environ.get("REBAR_READER_RERANK_MARGIN", "0.05"))
    except ValueError:
        return 0.05


def policy():
    value = os.environ.get("REBAR_READER_VERIFIER_POLICY", "conservative")
    return value if value in ("conservative", "strict") else "conservative"


def organ_binary():
    explicit = os.environ.get("REBAR_ORGAN_BIN")
    if explicit:
        return explicit if os.path.exists(explicit) else None
    return shutil.which("rebar-organ")


def model_path():
    path = os.environ.get("REBAR_READER_MODEL")
    return path if path and os.path.exists(path) else None


def _candidate_meta(candidate, evidence):
    """(doc_date, speaker, supporting text) for one fused candidate.

    The fused row carries a source label, not a date; the evidence row that
    contains the value is the one that can date it. When nothing matches, the
    metadata stays None and the reader's date/speaker features say "unknown"
    instead of guessing.
    """
    value = str(candidate.get("value") or "")
    best = None
    for row in evidence:
        text = str(row.get("text") or "") if isinstance(row, dict) else str(row)
        if value and value.lower() in text.lower():
            best = row
            break
    if best is None and evidence:
        best = evidence[0]
    if not isinstance(best, dict):
        return None, None, str(best or "")
    section = str(best.get("section") or "")
    speaker = "user" if "user" in section.lower() else (
        "assistant" if "assistant" in section.lower() else None)
    return section or None, speaker, str(best.get("text") or "")


def rerank(result, question, question_date=None, timeout=10.0):
    """Score the fused candidates with the Rust reader; returns the record.

    The record is always returned (with ``applied`` false and a reason when it
    could not run), so a caller can log the arm even when the binary or the
    model is missing.
    """
    record = {"enabled": True, "applied": False, "reason": "",
              "mode": None, "scores": []}
    fused = result.get("fused_answer") if isinstance(result, dict) else None
    candidates = (fused or {}).get("candidates") or []
    if not candidates:
        record["reason"] = "no candidates"
        return record
    binary = organ_binary()
    if binary is None:
        record["reason"] = "no rebar-organ binary"
        return record
    model = model_path()
    if model is None:
        record["reason"] = "no reader model"
        return record
    evidence = result.get("evidence") or []
    request_rows = []
    for index, candidate in enumerate(candidates[:64]):
        doc_date, speaker, text = _candidate_meta(candidate, evidence)
        request_rows.append({
            "id": str(index),
            "text": (str(candidate.get("value") or "") + "\n" + text)[:4000],
            "doc_date": doc_date,
            "speaker": speaker,
        })
    # The answer already in hand competes on the same scale. Without it,
    # "best candidate" always wins and every answer is replaced, which is
    # exactly the best-of-N failure the verifier research warns about.
    current = str(result.get("value") or "")
    current_meta = _candidate_meta({"value": current}, evidence)
    request_rows.append({
        "id": "current",
        "text": (current + "\n" + current_meta[2])[:4000],
        "doc_date": current_meta[0],
        "speaker": current_meta[1],
    })
    request = {"model": model, "query": question,
               "question_date": question_date,
               "candidates": request_rows, "top_k": len(request_rows)}
    try:
        proc = subprocess.run([binary, "reader-rerank"],
                              input=json.dumps(request), capture_output=True,
                              text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        record["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return record
    if proc.returncode != 0:
        record["reason"] = "reader-rerank failed: %s" % proc.stderr[-200:]
        return record
    try:
        reply = json.loads(proc.stdout)
    except ValueError as exc:
        record["reason"] = "bad reader-rerank json: %s" % exc
        return record
    ranked = reply.get("candidates") or []
    record.update({"mode": reply.get("mode"), "features": reply.get("features"),
                   "requested_unknown": reply.get("requested_unknown"),
                   "scores": ranked})
    if not ranked:
        record["reason"] = "no scores"
        return record
    current_index = "current"
    best = ranked[0]
    by_id = {row["id"]: row for row in ranked}
    current_score = by_id.get(current_index, {}).get("score", float("-inf"))
    if best["id"] != current_index and best["score"] > current_score + margin():
        chosen = candidates[int(best["id"])]
        result["value"] = str(chosen.get("value") or "")
        if "answer" in result:
            result["answer"] = result["value"]
        record["applied"] = True
        record["from"] = current
        record["to"] = result["value"]
        record["gain"] = best["score"] - current_score
    else:
        record["reason"] = "no candidate beat the margin"
    return record


def verify(result, question, question_date=None):
    verdict = V.verify_result(result, question, question_date,
                              threshold=threshold(), policy=policy())
    return verdict.to_json()


def apply_stage(result, question, question_date=None):
    """Run the enabled steps on one engine result in place; returns a record."""
    if not enabled() or not isinstance(result, dict):
        return None
    record = {"rerank": None, "verify": None}
    if rerank_enabled():
        record["rerank"] = rerank(result, question, question_date)
    if verify_enabled():
        record["verify"] = verify(result, question, question_date)
    result["reader_stage"] = record
    return record
