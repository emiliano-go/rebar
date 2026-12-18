"""Gates for eval_profile_pair's comparison logic, with no model in them.

The paired report is only as trustworthy as the three pieces that turn two
decodes into one verdict: the canonical tail (a trace arm's command, not its
derivation), the length bucket (the variable the attention window is supposed
to buy), and the exact McNemar (whether a paired difference could be a coin).
Each is a pure function, so each is pinned here rather than inferred from a
number in a doc.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_profile_pair as P  # noqa: E402


def test_canonical_tail():
    assert P.canonical_tail("tool meds | action create >> log my dose") == "log my dose"
    assert P.canonical_tail("plain command") == "plain command"
    # the last marker wins: a derivation may itself mention the hand-off
    assert P.canonical_tail("a >> b >> c") == "c"
    assert P.canonical_tail("  padded  ") == "padded"
    assert P.canonical_tail("") == ""


def test_normalise():
    assert P.normalise("  Add  MILK ") == "add milk"
    assert P.normalise("'quoted'") == "quoted"


def test_bucket_of():
    assert P.bucket_of(0) == "0-128"
    assert P.bucket_of(128) == "0-128"
    assert P.bucket_of(129) == "128-512"
    assert P.bucket_of(512) == "128-512"
    assert P.bucket_of(513) == "512-1024"
    assert P.bucket_of(2048) == "1024-2048"
    assert P.bucket_of(2049) == "2048-inf"


def test_wrap_to_is_exact_and_deterministic():
    text = "add milk to my shopping list"
    for length in (128, 512, 1024, 2048):
        for pos in ("mid", "tail", "head"):
            wrapped = P.wrap_to(text, length, pos)
            assert wrapped is not None, (length, pos)
            assert len(wrapped.encode()) == length, (length, pos, len(wrapped.encode()))
            assert text in wrapped
            assert P.wrap_to(text, length, pos) == wrapped
    # too short to hold the command and both fixed phrases: refused, not truncated
    assert P.wrap_to(text, 20) is None


def test_wrap_position_moves_the_command():
    text = "add milk"
    n = 1024
    head = P.wrap_to(text, n, "head")
    tail = P.wrap_to(text, n, "tail")
    assert head.index(text) < tail.index(text)
    # head: command near the front; tail: command near the end
    assert head.index(text) < 128
    assert tail.index(text) > n * 0.7


def test_mcnemar_exact():
    # no discordants is no evidence, not a perfect score
    assert P.mcnemar_exact([{"a": {"exact_tail": True}, "b": {"exact_tail": True}}]) == \
        {"b": 0, "c": 0, "p": 1.0}
    # 5-0 discordants: two-sided binomial p = 2 * (1/2)^5
    rows = [{"a": {"exact_tail": True}, "b": {"exact_tail": False}} for _ in range(5)]
    got = P.mcnemar_exact(rows)
    assert got["b"] == 5 and got["c"] == 0
    assert got["p"] == 0.0625
    # symmetric discordants cancel
    rows = ([{"a": {"exact_tail": True}, "b": {"exact_tail": False}}] * 3
            + [{"a": {"exact_tail": False}, "b": {"exact_tail": True}}] * 3)
    assert P.mcnemar_exact(rows)["p"] == 1.0


def test_summarise_pairs_by_row():
    pairs = [
        {"a": {"exact_tail": True, "exact_raw": True, "derived": False},
         "b": {"exact_tail": False, "exact_raw": False, "derived": True},
         "ce_a": 0.1, "ce_b": 0.5, "prompt_bytes": 50},
        {"a": {"exact_tail": False, "exact_raw": False, "derived": False},
         "b": {"exact_tail": True, "exact_raw": False, "derived": True},
         "ce_a": 0.3, "ce_b": 0.2, "prompt_bytes": 600},
    ]
    got = P.summarise(pairs)
    assert got["all"]["n"] == 2
    assert got["all"]["exact_tail_a"] == 50.0 and got["all"]["exact_tail_b"] == 50.0
    assert got["all"]["ce_a"] == 0.2 and got["all"]["ce_b"] == 0.35
    assert got["all"]["mcnemar_exact_tail"] == {"b": 1, "c": 1, "p": 1.0}
    assert set(got["buckets"]) == {"0-128", "512-1024"}


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   %s" % name)
            except AssertionError as exc:
                failed += 1
                print("FAIL %s  %r" % (name, exc))
    sys.exit(1 if failed else 0)
