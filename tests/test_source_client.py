"""Tests for organ.source.client: executor operations, cursor budgets, coverage, citations.

Every source here is a scripted fake. The lying sources return results that are shaped
correctly but whose completeness claims are false, so the client must catch them.
"""

import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import ContractError
from organ.graph.executor import Budgets, Catalogue, Executor
from organ.graph.store import EvidenceStore
from organ.source.client import Budget, SourceClient
from organ.source.contract import SourceError, ToolDeclaration

TS = "2026-01-02T00:00:00Z"
SEARCH = "docs_search"
READ = "docs_read"


def search_decl(level=3, name=SEARCH):
    fields = {1: ["hits"], 2: ["hits", "total", "truncated", "cursor"],
              3: ["hits", "total", "truncated", "cursor", "scope"]}[level]
    return ToolDeclaration(name=name, operation="search", access="read", level=level,
                           guarantees=tuple(dict.fromkeys(fields)))


READ_DECL = ToolDeclaration(name=READ, operation="read", access="read", level=1,
                            guarantees=("locator", "digest", "content"))


def hit(name, digest="sha256:a"):
    return {"locator": name, "digest": digest}


def scope(searched=("docs/",), skipped=()):
    return {"searched": list(searched), "skipped": list(skipped), "freshness": TS}


class Paged:
    """Serves scripted pages. A cursor is 'p:<index>'. Records every call it receives."""

    def __init__(self, *pages):
        self.pages = list(pages)
        self.calls = []

    def __call__(self, tool, args):
        self.calls.append((tool, dict(args)))
        index = int(args["cursor"].split(":")[1]) if "cursor" in args else 0
        return self.pages[index]


def page(hits, cursor=None, total=None, **extra):
    body = {"hits": hits, "total": len(hits) if total is None else total,
            "truncated": cursor is not None, "cursor": cursor, "scope": scope()}
    body.update(extra)
    return body


def client_for(call, decl=None, budget=Budget()):
    return SourceClient([decl or search_decl()], call, budget)


def codes(fetched):
    return [v.code for v in fetched.violations]


def test_tool_names_must_be_unique_and_declared():
    with pytest.raises(ContractError) as exc:
        SourceClient([search_decl(), search_decl()], Paged(), Budget())
    assert exc.value.reason == "duplicate_tool"
    client = client_for(Paged(page([])))
    with pytest.raises(ContractError) as exc:
        client.fetch("nope", {"query": "x"})
    assert exc.value.reason == "unknown_tool"


def test_budget_must_be_positive():
    with pytest.raises(ContractError) as exc:
        Budget(max_pages=0)
    assert exc.value.reason == "invalid_budget"


def test_follows_cursors_to_completion_and_aggregates_every_page():
    src = Paged(page([hit("a")], cursor="p:1", total=3),
                page([hit("b")], cursor="p:2", total=3),
                page([hit("c")], total=3))
    fetched = client_for(src).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "done"
    assert [c[1].get("cursor") for c in src.calls] == [None, "p:1", "p:2"]
    assert len(fetched.listing.items) == 3
    cov = fetched.coverage
    assert cov.complete and cov.stop_reason == "complete" and cov.pages == 3
    assert cov.total == 3
    assert "all" in cov.claims() and "count" in cov.claims()


def test_zero_hits_at_full_coverage_may_claim_absence():
    fetched = client_for(Paged(page([]))).fetch(SEARCH, {"query": "zzz"})
    assert fetched.result.status == "missing"
    assert fetched.result.reason == "no_items"
    assert fetched.coverage.may_claim_absent
    assert "not_found_in_scope" in fetched.coverage.claims()


def test_a_skip_blocks_the_absence_claim_even_at_level_3():
    skipped = scope(skipped=[{"locator": "scan.pdf", "reason": "no_text_layer"}])
    src = Paged(dict(page([]), scope=skipped))
    fetched = client_for(src).fetch(SEARCH, {"query": "zzz"})
    assert fetched.result.status == "missing"
    assert fetched.coverage.complete
    assert not fetched.coverage.may_claim_absent
    assert "not_found_in_scope" not in fetched.coverage.claims()


def test_level_2_source_never_claims_absence_though_it_is_complete():
    decl = search_decl(level=2)
    fetched = client_for(Paged(page([])), decl).fetch(SEARCH, {"query": "zzz"})
    assert fetched.coverage.complete
    assert not fetched.coverage.may_claim_absent
    assert "not_found_in_scope" not in fetched.coverage.claims()


def test_page_budget_stops_early_and_withholds_the_all_claim():
    src = Paged(*[page([hit(f"d{i}")], cursor=f"p:{i + 1}", total=50) for i in range(9)])
    fetched = client_for(src, budget=Budget(max_pages=3)).fetch(SEARCH, {"query": "x"})
    cov = fetched.coverage
    assert fetched.result.status == "done"
    assert len(src.calls) == 3
    assert not cov.complete and cov.stop_reason == "page_budget"
    assert "all" not in cov.claims() and "count" in cov.claims()


def test_item_budget_stops_between_pages():
    src = Paged(*[page([hit(f"d{i}"), hit(f"e{i}")], cursor=f"p:{i + 1}", total=20)
                  for i in range(9)])
    fetched = client_for(src, budget=Budget(max_items=4)).fetch(SEARCH, {"query": "x"})
    assert fetched.coverage.stop_reason == "item_budget"
    assert fetched.coverage.items == 4
    assert len(src.calls) == 2


def test_a_repeated_cursor_fails_the_fetch():
    def loop(tool, args):
        return page([hit("a")], cursor="p:1", total=5)

    fetched = client_for(loop).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert fetched.result.reason == "level_violation"
    assert codes(fetched) == ["cursor_repeated"]


def test_lying_source_claims_complete_but_returns_fewer_hits_than_total():
    liar = Paged(page([hit("a"), hit("b")], total=50))
    fetched = client_for(liar).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert codes(fetched) == ["count_mismatch"]
    assert fetched.coverage is None


def test_lying_source_drops_a_page_but_says_it_is_the_last():
    liar = Paged(page([hit("a")], cursor="p:1", total=3),
                 page([hit("b")], total=3))
    fetched = client_for(liar).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert codes(fetched) == ["count_mismatch"]


def test_lying_source_changes_its_total_between_pages():
    liar = Paged(page([hit("a")], cursor="p:1", total=2), page([hit("b")], total=3))
    fetched = client_for(liar).fetch(SEARCH, {"query": "x"})
    assert codes(fetched) == ["total_changed"]


def test_lying_source_sets_truncated_false_while_sending_a_cursor():
    liar = Paged(dict(page([hit("a")], total=1), cursor="p:1", truncated=False))
    fetched = client_for(liar).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert codes(fetched) == ["inconsistent"]


def test_lying_source_with_no_coverage_fails_at_level_3():
    liar = Paged({"hits": [hit("a")], "total": 1, "truncated": False, "cursor": None})
    fetched = client_for(liar).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert codes(fetched) == ["missing_field"]


def test_level_1_result_is_taken_as_a_single_page_with_no_completeness_claim():
    src = Paged({"hits": [hit("a")]})
    fetched = client_for(src, search_decl(level=1)).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "done"
    assert len(src.calls) == 1
    assert not fetched.coverage.complete
    assert fetched.coverage.stop_reason == "level_below_2"
    assert "all" not in fetched.coverage.claims()


def test_level_0_is_quoted_as_generic_output_and_not_parsed():
    decl = ToolDeclaration(name=SEARCH, operation="search", access="read", level=0)
    fetched = client_for(Paged({"whatever": [1, 2]}), decl).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "done"
    assert fetched.result.value == {"generic": {"whatever": [1, 2]}}
    assert fetched.coverage is None


def test_tool_refusals_map_to_missing_or_failed():
    def refuse(code):
        def call(tool, args):
            raise SourceError(code, "refused")
        return call

    missing = client_for(refuse("not_found")).fetch(SEARCH, {"query": "x"})
    assert (missing.result.status, missing.result.reason) == ("missing", "not_found")
    failed = client_for(refuse("unsupported_mode")).fetch(SEARCH, {"query": "x"})
    assert (failed.result.status, failed.result.reason) == ("failed", "unsupported_mode")


def test_a_result_that_is_not_json_fails_as_invalid():
    decl = ToolDeclaration(name=SEARCH, operation="search", access="read", level=0)

    def odd(tool, args):
        return {"generic": {1, 2}}
    fetched = client_for(odd, decl).fetch(SEARCH, {"query": "x"})
    assert fetched.result.status == "failed"
    assert fetched.result.reason == "invalid_result"
    assert codes(fetched) == ["not_json"]


def test_a_set_in_a_level_3_result_is_a_level_violation_not_a_crash():
    fetched = client_for(lambda t, a: {"hits": {1, 2}}).fetch(SEARCH, {"query": "x"})
    assert fetched.result.reason == "level_violation"
    assert codes(fetched) == ["missing_items"]


def test_arguments_are_checked_against_the_operation_schema():
    fetched = client_for(Paged(page([]))).fetch(SEARCH, {"query": 5})
    assert fetched.result.status == "failed"
    assert fetched.result.reason == "invalid_arguments"


def test_read_is_checked_and_returns_content_and_digest():
    def read(tool, args):
        return {"locator": args["locator"], "digest": "sha256:a", "content": "the text"}
    client = SourceClient([READ_DECL], read, Budget())
    fetched = client.fetch(READ, {"locator": "docs/a.md"})
    assert fetched.result.status == "done"
    assert fetched.result.value["content"] == "the text"
    assert fetched.result.evidence[0][0] == "text"


def test_read_without_a_digest_breaks_level_1():
    client = SourceClient([READ_DECL], lambda t, a: {"locator": "x", "content": "y"}, Budget())
    fetched = client.fetch(READ, {"locator": "x"})
    assert fetched.result.status == "failed"
    assert codes(fetched) == ["missing_field"]


def make_docs(content="the text", digest="sha256:a"):
    def read(tool, args):
        return {"locator": args["locator"], "digest": digest, "content": content}
    return SourceClient([READ_DECL], read, Budget())


def test_citation_is_verified_when_the_digest_still_matches():
    cite = make_docs().cite(READ, "docs/a.md", "sha256:a")
    assert cite.verified and cite.reason == "digest_match"


def test_citation_fails_when_the_source_changed_underneath():
    cite = make_docs(digest="sha256:b").cite(READ, "docs/a.md", "sha256:a")
    assert not cite.verified and cite.reason == "digest_changed"


def test_citation_fails_when_the_read_returns_another_locator():
    def swap(tool, args):
        return {"locator": "docs/other.md", "digest": "sha256:a", "content": "x"}
    cite = SourceClient([READ_DECL], swap, Budget()).cite(READ, "docs/a.md", "sha256:a")
    assert not cite.verified and cite.reason == "locator_mismatch"


def test_citation_needs_a_read_tool_at_level_1_or_more():
    client = SourceClient([search_decl(), READ_DECL], lambda t, a: {}, Budget())
    with pytest.raises(ContractError) as exc:
        client.cite(SEARCH, "docs/a.md", "sha256:a")
    assert exc.value.reason == "not_citable"


def test_missing_file_on_reread_is_not_verified():
    def gone(tool, args):
        raise SourceError("not_found", "deleted")
    cite = SourceClient([READ_DECL], gone, Budget()).cite(READ, "docs/a.md", "sha256:a")
    assert not cite.verified and cite.reason == "not_found"


def test_scan_accounts_for_every_item_across_pages():
    decl = ToolDeclaration(name="scanner", operation="scan", access="read", level=3,
                           guarantees=("hits", "total", "truncated", "cursor",
                                       "items_checked", "scope"))

    def scan_page(index, cursor, checked, skipped):
        body = {"hits": [hit(f"f{index}")], "total": 4, "truncated": cursor is not None,
                "cursor": cursor, "items_checked": checked,
                "scope": scope(skipped=skipped)}
        return body

    pages = [scan_page(0, "p:1", 2, []),
             scan_page(1, None, 1, [{"locator": "big.bin", "reason": "too_large"}])]
    src = Paged(*pages)
    fetched = SourceClient([decl], src, Budget()).fetch("scanner", {"predicate": "x"})
    assert fetched.result.status == "done"
    assert fetched.coverage.complete
    assert fetched.coverage.skipped[0].reason == "too_large"


def test_scan_that_drops_items_fails_the_accounting_check():
    decl = ToolDeclaration(name="scanner", operation="scan", access="read", level=2,
                           guarantees=("hits", "total", "truncated", "cursor",
                                       "items_checked"))
    liar = Paged({"hits": [], "total": 9, "truncated": False, "cursor": None,
                  "items_checked": 2})
    fetched = SourceClient([decl], liar, Budget()).fetch("scanner", {"predicate": "x"})
    assert codes(fetched) == ["count_mismatch"]


def test_executor_runs_a_declared_tool_as_an_operation_with_evidence():
    src = Paged(page([hit("a")], cursor="p:1", total=2), page([hit("b")], total=2))
    client = client_for(src)
    store = EvidenceStore()
    executor = Executor(Catalogue(client.operations()), store, Budgets())
    (obs,) = executor.execute(PlanDelta(turn_id="t", planner_step=0, add_nodes=(
        TaskNode(id="s1", operation=SEARCH, arguments={"query": "x"}),)))
    assert obs.status == "done"
    assert obs.producer == f"source:{SEARCH}"
    assert obs.evidence_ids == ("ev_1",)
    item = store.get("ev_1")
    assert item["kind"] == "collection"
    assert item["source"] == {"tool": SEARCH, "operation": "search"}


def test_executor_turns_a_lying_source_into_a_failed_observation():
    client = client_for(Paged(page([hit("a")], total=40)))
    executor = Executor(Catalogue(client.operations()), EvidenceStore())
    (obs,) = executor.execute(PlanDelta(turn_id="t", planner_step=0, add_nodes=(
        TaskNode(id="s1", operation=SEARCH, arguments={"query": "x"}),)))
    assert obs.status == "failed"
    assert obs.reason == "level_violation"


def test_executor_missing_observation_when_no_items():
    client = client_for(Paged(page([])))
    executor = Executor(Catalogue(client.operations()), EvidenceStore())
    (obs,) = executor.execute(PlanDelta(turn_id="t", planner_step=0, add_nodes=(
        TaskNode(id="s1", operation=SEARCH, arguments={"query": "zzz"}),)))
    assert obs.status == "missing"
    assert obs.reason == "no_items"
