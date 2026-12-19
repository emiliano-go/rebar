"""Tests for the optional reader stage's flags and safety behaviour.

Run: python3 tool_system/reader_stage_test.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_stage as RS  # noqa: E402

FAILED = []
FLAGS = ("REBAR_READER_STAGE", "REBAR_READER_RERANK", "REBAR_READER_VERIFIER",
         "REBAR_READER_MODEL", "REBAR_ORGAN_BIN", "REBAR_READER_VERIFIER_POLICY",
         "REBAR_READER_VERIFIER_THRESHOLD", "REBAR_READER_RERANK_MARGIN")


def gate(name, condition, detail=""):
    if condition:
        print("ok %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


class env:
    """Set flags for one block and restore the old environment after it."""

    def __init__(self, **values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for name in FLAGS:
            self.saved[name] = os.environ.get(name)
            os.environ.pop(name, None)
        for name, value in self.values.items():
            os.environ[name] = value

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def result():
    return {"value": "I live in Montevideo.",
            "evidence": [{"text": "### User: 2023-04-10\nI live in Montevideo.",
                          "section": "2023-04-10 User"}],
            "fused_answer": {"candidates": [
                {"value": "2023-04-10"}, {"value": "I live in Montevideo."}]}}


def test_default_is_off():
    with env():
        gate("stage is off by default", not RS.enabled())
        gate("rerank is off by default", not RS.rerank_enabled())
        gate("verifier is off by default", not RS.verify_enabled())
        gate("no stage, no record", RS.apply_stage(result(), "Where?") is None)


def test_flags_gate_each_step():
    with env(REBAR_READER_STAGE="1"):
        gate("stage on", RS.enabled())
        gate("rerank still off", not RS.rerank_enabled())
        gate("verifier still off", not RS.verify_enabled())
    with env(REBAR_READER_STAGE="1", REBAR_READER_VERIFIER="1"):
        gate("verifier on", RS.verify_enabled())
    with env(REBAR_READER_VERIFIER="1"):
        gate("a step flag alone does not enable the stage", not RS.verify_enabled())


def test_missing_model_or_binary_is_a_reason_not_a_crash():
    with env(REBAR_READER_STAGE="1", REBAR_READER_RERANK="1",
             REBAR_ORGAN_BIN="/nonexistent/organ",
             REBAR_READER_MODEL="/nonexistent/model.bin"):
        record = RS.apply_stage(result(), "Where do I live?")
        gate("stage still records", record is not None, record)
        gate("rerank skipped with a reason",
             record["rerank"]["applied"] is False
             and bool(record["rerank"]["reason"]), record["rerank"])


def test_verifier_step_records_and_is_conservative():
    with env(REBAR_READER_STAGE="1", REBAR_READER_VERIFIER="1"):
        got = result()
        record = RS.apply_stage(got, "Where do I live?", "2023-05-01")
        gate("verifier recorded", record["verify"] is not None, record)
        gate("supported answer is kept", got["value"] == "I live in Montevideo.",
             got)
    with env(REBAR_READER_STAGE="1", REBAR_READER_VERIFIER="1",
             REBAR_READER_VERIFIER_POLICY="strict"):
        got = {"value": "the rent is $4321", "evidence": [
            {"text": "My rent is $800.", "section": "2023-01-10 User"}]}
        RS.apply_stage(got, "What is my rent now?", "2023-05-01")
        gate("strict policy can abstain", got.get("status") == "abstain", got)


def test_margin_and_threshold_are_validated():
    with env(REBAR_READER_RERANK_MARGIN="not a number"):
        gate("bad margin falls back", RS.margin() == 0.05)
    with env(REBAR_READER_VERIFIER_THRESHOLD="not a number"):
        gate("bad threshold falls back", RS.threshold() == 0.0)
    with env(REBAR_READER_VERIFIER_POLICY="nonsense"):
        gate("bad policy falls back", RS.policy() == "conservative")


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("%d failed" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
