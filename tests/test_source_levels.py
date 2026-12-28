"""Tests for organ.source.levels: each level's checks, cumulative levels and aggregate totals."""

import pytest

from organ.graph.errors import ContractError
from organ.source.levels import check_aggregate, check_result, claims_for

TS = "2026-01-02T03:04:05Z"


def hit(name, digest="sha256:a"):
    return {"locator": name, "digest": digest}


def scope(searched=("root/",), skipped=(), freshness=TS):
    out = {"searched": list(searched), "skipped": list(skipped)}
    if freshness is not None:
        out["freshness"] = freshness
    return out


def full_search(**overrides):
    page = {"hits": [hit("a.md")], "total": 1, "truncated": False, "cursor": None,
            "scope": scope()}
    page.update(overrides)
    return page


def codes(violations):
    return [v.code for v in violations]


def test_level_0_is_never_checked():
    assert check_result("search", {"anything": 1}, 0) == ()
    assert check_result("search", "not even an object", 0) == ()


def test_a_clean_level_3_search_page_passes():
    assert check_result("search", full_search(), 3) == ()


def test_non_object_results_fail_at_every_checked_level():
    assert codes(check_result("search", [], 1)) == ["wrong_type"]
    assert codes(check_result("read", None, 1)) == ["wrong_type"]


def test_level_1_needs_locators_and_digests_on_hits():
    assert check_result("search", {"hits": [hit("a")]}, 1) == ()
    assert codes(check_result("search", {"hits": [{"locator": "a"}]}, 1)) == ["missing_field"]


def test_level_1_does_not_demand_level_2_fields():
    assert check_result("search", {"hits": [hit("a")]}, 1) == ()


def test_level_2_needs_total_truncated_and_cursor_keys():
    page = {"hits": [hit("a")]}
    assert codes(check_result("search", page, 2)) == ["missing_field"] * 3


def test_level_2_rejects_truncated_without_cursor_and_cursor_without_truncated():
    no_cursor = full_search(truncated=True, cursor=None)
    assert codes(check_result("search", no_cursor, 2)) == ["inconsistent"]
    stray = full_search(truncated=False, cursor="offset:9")
    assert codes(check_result("search", stray, 2)) == ["inconsistent"]


def test_level_2_rejects_more_hits_than_total():
    page = full_search(total=0)
    assert "inconsistent" in codes(check_result("search", page, 2))


def test_level_3_needs_a_scope_and_a_searched_set():
    page = {"hits": [], "total": 0, "truncated": False, "cursor": None}
    assert codes(check_result("search", page, 3)) == ["missing_field"]
    empty = full_search(scope=scope(searched=()))
    assert codes(check_result("search", empty, 3)) == ["empty_scope"]


def test_level_3_needs_a_valid_freshness_time():
    missing = full_search(scope=scope(freshness=None))
    assert codes(check_result("search", missing, 3)) == ["missing_field"]
    stale = full_search(scope=scope(freshness="yesterday"))
    assert codes(check_result("search", stale, 3)) == ["bad_timestamp"]


def test_level_3_rejects_a_skip_without_a_reason():
    page = full_search(scope=scope(skipped=[{"locator": "x.pdf", "reason": " "}]))
    assert codes(check_result("search", page, 3)) == ["wrong_type"]
    no_reason = full_search(scope=scope(skipped=[{"locator": "x.pdf"}]))
    assert codes(check_result("search", no_reason, 3)) == ["missing_field"]


def test_levels_are_cumulative_so_level_3_checks_level_2_too():
    page = {"hits": [hit("a")], "scope": scope()}
    assert "missing_field" in codes(check_result("search", page, 3))


def test_scan_must_report_items_checked_at_level_2():
    page = {"hits": [hit("a")], "total": 1, "truncated": False, "cursor": None}
    assert codes(check_result("scan", page, 2)) == ["missing_field"]
    ok = dict(page, items_checked=1)
    assert check_result("scan", ok, 2) == ()


def test_scan_checked_plus_skipped_cannot_exceed_total():
    page = {"hits": [], "total": 2, "truncated": False, "cursor": None, "items_checked": 2,
            "scope": scope(skipped=[{"locator": "x", "reason": "too_large"}])}
    assert "inconsistent" in codes(check_result("scan", page, 3))


def test_query_rows_are_checked_as_a_list_and_need_key_columns_at_level_1():
    assert check_result("query", {"rows": [{"id": 1}], "key_columns": ["id"]}, 1) == ()
    assert codes(check_result("query", {"rows": []}, 1)) == ["missing_field"]
    gap = {"rows": [{"id": 1}, {"name": "x"}], "key_columns": ["id"]}
    assert codes(check_result("query", gap, 1)) == ["inconsistent"]


def test_catalogue_entries_need_ids_at_level_1():
    assert check_result("catalogue", {"sources": [{"id": "s"}]}, 1) == ()
    assert codes(check_result("catalogue", {"sources": [{"title": "t"}]}, 1)) == [
        "missing_field"]


def test_read_is_checked_at_level_1_and_needs_content():
    good = {"locator": "a", "digest": "d", "content": "text"}
    assert check_result("read", good, 1) == ()
    assert codes(check_result("read", {"locator": "a", "digest": "d"}, 1)) == [
        "missing_field"]


def test_unknown_levels_are_a_contract_error():
    with pytest.raises(ContractError) as exc:
        check_result("search", {}, 7)
    assert exc.value.reason == "invalid_level"


def test_claims_grow_with_the_level():
    assert claims_for(0) == {"quote"}
    assert claims_for(1) == {"quote", "cite", "reread"}
    assert claims_for(2) >= {"count", "all"}
    assert "not_found_in_scope" in claims_for(3)
    assert "not_found_in_scope" not in claims_for(2)


def test_aggregate_counts_collected_items_for_search():
    assert check_aggregate("search", 3, 3, 0, 0) == ()
    assert codes(check_aggregate("search", 5, 3, 0, 0)) == ["count_mismatch"]


def test_aggregate_for_scan_counts_checked_plus_skipped():
    assert check_aggregate("scan", 5, 0, 4, 1) == ()
    assert codes(check_aggregate("scan", 5, 0, 4, 0)) == ["count_mismatch"]
