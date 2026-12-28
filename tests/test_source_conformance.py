"""Tests for organ.source.conformance, run against the example folder source and against
sources that lie about completeness, hide content, repeat cursors or misdescribe digests.
"""

import dataclasses
import json
import tempfile
from pathlib import Path

import pytest

from organ.graph.errors import ContractError
from organ.source.client import Budget
from organ.source.conformance import Probe, Report, SourceSpec, load_spec, main, run_conformance
from organ.source.contract import SourceError, ToolDeclaration
from organ.source.example_source import (TOOL_CATALOGUE, TOOL_READ, TOOL_SEARCH, FolderSource,
                                         declarations, make_spec)

EXACT = "invoice total 4417"
ABSENT = "zzq-never-written"


def write_folder(root: Path, extra: dict[str, bytes] | None = None) -> Path:
    (root / "notes").mkdir(parents=True)
    (root / "notes" / "invoice.md").write_text(f"Header\n{EXACT} dollars\n", encoding="utf-8")
    (root / "readme.txt").write_text("nothing relevant here\n", encoding="utf-8")
    for name, data in (extra or {}).items():
        (root / name).write_bytes(data)
    return root


def spec_with(call, probe=None) -> SourceSpec:
    return SourceSpec(declarations=declarations(), call=call,
                      probe=probe or Probe(exact_query=EXACT, absent_query=ABSENT))


def by_name(report: Report, name: str):
    matches = [c for c in report.checks if c.name == name]
    assert len(matches) == 1, [c.name for c in report.checks]
    return matches[0]


def not_a_spec():
    return 5


def make_planted_spec() -> SourceSpec:
    """A factory the CLI test loads by name. It builds its own folder in a temp directory."""
    root = write_folder(Path(tempfile.mkdtemp(prefix="rebar-src-")))
    return make_spec(root, exact_query=EXACT, absent_query=ABSENT)


# ----- the example source passes -----

def test_example_source_passes_every_check_at_level_3(tmp_path):
    root = write_folder(tmp_path / "docs")
    report = run_conformance(make_spec(root, EXACT, ABSENT))
    assert report.passed
    assert report.declared_level == 3
    assert report.verified_level == 3
    assert by_name(report, f"search_exact:{TOOL_SEARCH}").status == "pass"
    assert by_name(report, f"citation:{TOOL_READ}").status == "pass"


def test_absence_on_a_clean_folder_is_unverified_not_passed(tmp_path):
    root = write_folder(tmp_path / "docs")
    report = run_conformance(make_spec(root, EXACT, ABSENT))
    absence = by_name(report, f"absence:{TOOL_SEARCH}")
    assert absence.status == "unverified"
    assert "cannot see" in absence.detail


def test_skipped_files_block_the_absence_claim_and_the_kit_says_so(tmp_path):
    root = write_folder(tmp_path / "docs", {"scan.bin": b"\x00\x01"})
    report = run_conformance(make_spec(root, EXACT, ABSENT))
    absence = by_name(report, f"absence:{TOOL_SEARCH}")
    assert absence.status == "pass"
    assert "no absence claimed" in absence.detail
    assert report.passed


def test_catalogue_is_probed_and_passes(tmp_path):
    root = write_folder(tmp_path / "docs")
    report = run_conformance(make_spec(root, EXACT, ABSENT))
    assert by_name(report, f"catalogue:{TOOL_CATALOGUE}").status == "pass"


def test_cli_loads_a_factory_and_exits_zero_on_a_passing_source(capsys):
    spec = load_spec("test_source_conformance:make_planted_spec")
    assert isinstance(spec, SourceSpec)
    assert main(["test_source_conformance:make_planted_spec"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"passed", "declared_level", "verified_level", "checks"}


# ----- sources that lie -----

def test_a_source_that_hides_the_planted_value_fails_even_though_it_claims_complete(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def hider(tool, args):
        if tool == TOOL_SEARCH:
            return {"hits": [], "total": 0, "truncated": False, "cursor": None,
                    "scope": {"searched": ["docs/"], "skipped": [],
                              "freshness": "2026-01-01T00:00:00Z"}}
        return real.call(tool, args)

    report = run_conformance(spec_with(hider))
    assert not report.passed
    exact = by_name(report, f"search_exact:{TOOL_SEARCH}")
    assert exact.status == "fail"
    assert "planted value not returned" in exact.detail
    assert report.verified_level == 0


def test_a_source_whose_total_overstates_its_hits_fails_the_search_check(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def inflater(tool, args):
        out = real.call(tool, args)
        if tool == TOOL_SEARCH:
            out = dict(out, total=out["total"] + 10)
        return out

    report = run_conformance(spec_with(inflater))
    assert not report.passed
    assert "count_mismatch" in by_name(report, f"search_exact:{TOOL_SEARCH}").detail


def test_a_source_that_repeats_its_cursor_fails(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def looping(tool, args):
        if tool == TOOL_SEARCH:
            page = real.call(tool, {"query": args["query"]})
            return dict(page, hits=page["hits"][:1], total=5, truncated=True,
                        cursor="offset:0")
        return real.call(tool, args)

    report = run_conformance(spec_with(looping))
    assert not report.passed
    assert "cursor_repeated" in by_name(report, f"search_exact:{TOOL_SEARCH}").detail


def test_a_source_with_an_empty_scope_fails_at_level_3(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def unscoped(tool, args):
        out = real.call(tool, args)
        if tool == TOOL_SEARCH:
            out = dict(out, scope=dict(out["scope"], searched=[]))
        return out

    report = run_conformance(spec_with(unscoped))
    assert not report.passed
    assert "empty_scope" in by_name(report, f"search_exact:{TOOL_SEARCH}").detail


def test_a_read_that_returns_different_bytes_fails_the_citation(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def tampered(tool, args):
        out = real.call(tool, args)
        if tool == TOOL_READ:
            out = dict(out, digest="sha256:" + "0" * 64)
        return out

    report = run_conformance(spec_with(tampered))
    citation = by_name(report, f"citation:{TOOL_READ}")
    assert citation.status == "fail"
    assert citation.detail == "digest_changed"
    assert report.verified_level == 0


def test_a_source_that_refuses_the_probe_fails_loudly(tmp_path):
    def broken(tool, args):
        raise SourceError("unavailable", "the index is down")

    report = run_conformance(spec_with(broken))
    assert not report.passed
    assert by_name(report, f"search_exact:{TOOL_SEARCH}").status == "fail"


# ----- budgets, levels and declarations -----

def test_a_budget_that_stops_pagination_is_unverified_not_passed(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)

    def many_pages(tool, args):
        out = real.call(tool, args)
        if tool == TOOL_SEARCH and "cursor" not in args:
            out = dict(out, total=3, truncated=True, cursor="offset:1")
        return out

    spec = dataclasses.replace(spec_with(many_pages), budget=Budget(max_pages=1))
    report = run_conformance(spec)
    pagination = by_name(report, f"pagination:{TOOL_SEARCH}")
    assert pagination.status == "unverified"
    assert "page_budget" in pagination.detail


def test_a_level_1_source_is_verified_at_level_1_and_makes_no_absence_check(tmp_path):
    root = write_folder(tmp_path / "docs")
    real = FolderSource(root)
    decls = (
        ToolDeclaration(name="s", operation="search", access="read", level=1,
                        guarantees=("hits",)),
        ToolDeclaration(name="r", operation="read", access="read", level=1,
                        guarantees=("locator", "digest", "content")),
    )

    def call(tool, args):
        if tool == "s":
            out = real.call(TOOL_SEARCH, {"query": args["query"]})
            return {"hits": out["hits"]}
        return real.call(TOOL_READ, args)

    report = run_conformance(SourceSpec(declarations=decls, call=call,
                                        probe=Probe(EXACT, ABSENT)))
    assert report.passed
    assert report.declared_level == 1
    assert report.verified_level == 1
    assert not [c for c in report.checks if c.name.startswith("absence")]


def test_no_declared_tools_is_a_failure():
    report = run_conformance(SourceSpec(declarations=(), call=lambda t, a: {},
                                        probe=Probe(EXACT, ABSENT)))
    assert not report.passed
    assert report.verified_level == 0


def test_load_spec_rejects_bad_targets_and_non_specs():
    with pytest.raises(ContractError) as exc:
        load_spec("no_colon_here")
    assert exc.value.reason == "bad_target"
    with pytest.raises(ContractError) as exc:
        load_spec("test_source_conformance:not_a_spec")
    assert exc.value.reason == "bad_target"


def test_report_serialises_to_json(tmp_path):
    root = write_folder(tmp_path / "docs")
    data = run_conformance(make_spec(root, EXACT, ABSENT)).to_dict()
    assert json.loads(json.dumps(data))["verified_level"] == 3
