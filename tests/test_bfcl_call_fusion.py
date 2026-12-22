"""Call fusion: the partial calls of one request become one call.

``bfcl_run.fuse_calls`` is the pure rule the official runner applies on
categories whose answer is a single call (``BFCL_CALL_FUSION=0`` disables
it).  These tests pin its structural promises: it never invents a call
across function names, it keeps every non-empty argument, and a value that
the turn actually states beats one that does not.
"""
import sys

from bfcl_run import fuse_calls


def test_disjoint_fragments_are_unioned():
    calls = [{"f": {"base": 10}}, {"f": {"height": 5}}]
    fused, changed = fuse_calls(calls, "triangle base 10 height 5")
    assert changed
    assert fused == [{"f": {"base": 10, "height": 5}}]


def test_grounded_value_wins_a_conflict():
    calls = [{"f": {"unit": "units", "base": 10}},
             {"f": {"unit": "height of 5 units", "base": 10}}]
    fused, changed = fuse_calls(calls, "base 10 and height 5 units")
    assert changed
    assert fused == [{"f": {"unit": "units", "base": 10}}]


def test_ungrounded_incumbent_yields_to_later_grounded_value():
    calls = [{"f": {"city": "somewhere?"}},
             {"f": {"city": "Seattle", "pop": 1}}]
    fused, _ = fuse_calls(calls, "population of Seattle")
    assert fused == [{"f": {"city": "Seattle", "pop": 1}}]


def test_equal_values_collapse():
    calls = [{"f": {"a": 1, "b": [1, 2]}}, {"f": {"a": 1, "b": [1, 2]}}]
    fused, changed = fuse_calls(calls, "a 1 b [1, 2]")
    assert changed
    assert fused == [{"f": {"a": 1, "b": [1, 2]}}]


def test_one_call_is_unchanged():
    calls = [{"f": {"a": 1}}]
    assert fuse_calls(calls, "a 1") == (calls, False)


def test_no_calls_is_unchanged():
    assert fuse_calls([], "") == ([], False)


def test_different_functions_are_not_fused():
    calls = [{"f": {"a": 1}}, {"g": {"b": 2}}]
    assert fuse_calls(calls, "f a 1 and g b 2") == (calls, False)


def test_empty_values_do_not_shadow_a_binding():
    calls = [{"f": {"a": 1}}, {"f": {"a": None, "b": ""}}, {"f": {"a": []}}]
    fused, _ = fuse_calls(calls, "a 1")
    assert fused == [{"f": {"a": 1}}]


def test_container_values_compare_by_content():
    calls = [{"f": {"opts": {"x": 1, "y": 2}}},
             {"f": {"opts": {"y": 2, "x": 1}}}]
    fused, _ = fuse_calls(calls, "")
    assert fused == [{"f": {"opts": {"x": 1, "y": 2}}}]


def test_grounding_is_case_insensitive():
    calls = [{"f": {"city": "PARIS"}}, {"f": {"city": "paris"}}]
    fused, _ = fuse_calls(calls, "weather in Paris")
    assert fused == [{"f": {"city": "PARIS"}}]


def test_fusion_is_gated_to_single_call_categories():
    from bfcl_official import _expects_one_call

    for category in ("simple", "multiple", "java", "javascript",
                     "live_simple", "live_multiple"):
        assert _expects_one_call(category), category
    for category in ("parallel", "parallel_multiple", "live_parallel",
                     "live_parallel_multiple", "multi_turn_base",
                     "live_relevance", "irrelevance"):
        assert not _expects_one_call(category), category


def test_fusion_flag_reads_the_environment(monkeypatch):
    from bfcl_official import _call_fusion_on

    monkeypatch.delenv("BFCL_CALL_FUSION", raising=False)
    assert _call_fusion_on()
    monkeypatch.setenv("BFCL_CALL_FUSION", "1")
    assert _call_fusion_on()
    monkeypatch.setenv("BFCL_CALL_FUSION", "0")
    assert not _call_fusion_on()
