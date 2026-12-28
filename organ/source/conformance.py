"""Conformance kit for rebar.source/v1. Runs against any source with no model weights.

A third party writes a factory that returns a SourceSpec (declarations, a transport and two
probe strings), then runs:

    python -m organ.source.conformance my_package.my_source:make_spec

The kit calls each declared tool, checks every result against its declared level, follows
cursors, re-reads cited locators, and checks that absence is only claimed with full
coverage. Each check has a status: pass, fail, unverified or skip. "unverified" means the
kit cannot see the source's full content, so it cannot confirm a claim. It is never
reported as a pass. The kit only sees what the source returns, so it proves consistency,
not truth.
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from organ.graph.errors import ContractError
from organ.source.client import Budget, Fetched, SourceClient
from organ.source.contract import Hit, ToolDeclaration

STATUSES = ("pass", "fail", "unverified", "skip")
Transport = Callable[[str, dict[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class Probe:
    """Two strings the kit searches for. `exact_query` must exist in the source and
    `absent_query` must not. `arguments` gives extra arguments per tool name."""

    exact_query: str
    absent_query: str
    arguments: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceSpec:
    """Everything the kit needs about one source."""

    declarations: tuple[ToolDeclaration, ...]
    call: Transport
    probe: Probe
    budget: Budget = Budget()


@dataclass(frozen=True)
class Check:
    """One check. `level` is the lowest conformance level it is evidence for."""

    name: str
    level: int
    status: str
    detail: str

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ContractError("invalid_status", f"status must be one of {STATUSES}")


@dataclass(frozen=True)
class Report:
    """The kit's findings. `verified_level` is the highest level no failing check undercuts."""

    checks: tuple[Check, ...]
    declared_level: int
    verified_level: int

    @property
    def passed(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "declared_level": self.declared_level,
            "verified_level": self.verified_level,
            "checks": [check.__dict__ for check in self.checks],
        }


def _detail(fetched: Fetched) -> str:
    if fetched.violations:
        return "; ".join(f"{v.code}: {v.message}" for v in fetched.violations)
    return fetched.result.reason or fetched.result.status


def _status_check(name: str, level: int, fetched: Fetched, ok_detail: str) -> Check:
    if fetched.result.status == "done":
        return Check(name, level, "pass", ok_detail)
    return Check(name, level, "fail", _detail(fetched))


def _pagination(name: str, fetched: Fetched, level: int) -> Check | None:
    if fetched.coverage is None or level < 2:
        return None
    coverage = fetched.coverage
    if coverage.complete:
        return Check(f"pagination:{name}", 2, "pass",
                     f"complete after {coverage.pages} page(s)")
    if coverage.stop_reason in ("page_budget", "item_budget"):
        return Check(f"pagination:{name}", 2, "unverified",
                     f"stopped by {coverage.stop_reason}; raise the budget to verify")
    return Check(f"pagination:{name}", 2, "fail", coverage.stop_reason)


def _probe_search(client: SourceClient, decl: ToolDeclaration, spec: SourceSpec,
                  checks: list[Check]) -> Fetched:
    extra = dict(spec.probe.arguments.get(decl.name, {}))
    exact = client.fetch(decl.name, {**extra, "query": spec.probe.exact_query})
    if exact.result.status == "done":
        checks.append(Check(f"search_exact:{decl.name}", 1, "pass",
                            f"{len(exact.listing.items)} hit(s) for the planted value"))
    else:
        checks.append(Check(f"search_exact:{decl.name}", 1, "fail",
                            f"planted value not returned: {_detail(exact)}"))
    pagination = _pagination(decl.name, exact, decl.level)
    if pagination is not None:
        checks.append(pagination)
    if decl.level >= 3:
        checks.append(_absence(client, decl, spec, extra))
    return exact


def _absence(client: SourceClient, decl: ToolDeclaration, spec: SourceSpec,
             extra: Mapping[str, Any]) -> Check:
    absent = client.fetch(decl.name, {**extra, "query": spec.probe.absent_query})
    name = f"absence:{decl.name}"
    if absent.result.status == "done":
        return Check(name, 3, "skip", "absent probe matched; choose another absent probe")
    if absent.result.status != "missing":
        return Check(name, 3, "fail", _detail(absent))
    if absent.coverage is not None and absent.coverage.may_claim_absent:
        return Check(name, 3, "unverified",
                     "source claims full coverage with no hits; the kit cannot see its "
                     "full content to confirm the claim")
    return Check(name, 3, "pass", "no absence claimed: coverage is not full")


def _probe_other(client: SourceClient, decl: ToolDeclaration, spec: SourceSpec,
                 checks: list[Check]) -> None:
    name = decl.name
    if name not in spec.probe.arguments and decl.operation != "catalogue":
        checks.append(Check(f"{decl.operation}:{name}", 1, "skip",
                            "no probe arguments supplied for this tool"))
        return
    fetched = client.fetch(name, dict(spec.probe.arguments.get(name, {})))
    checks.append(_status_check(f"{decl.operation}:{name}", 1, fetched, "ok"))
    pagination = _pagination(name, fetched, decl.level)
    if pagination is not None:
        checks.append(pagination)


def _citation(client: SourceClient, exact: Fetched | None, read_tools: list[ToolDeclaration],
              checks: list[Check]) -> None:
    if not read_tools:
        checks.append(Check("citation", 1, "skip", "no read tool declared"))
        return
    hits = [item for item in (exact.listing.items if exact and exact.listing else ())
            if isinstance(item, Hit)]
    if not hits:
        checks.append(Check("citation", 1, "skip", "no hit to cite"))
        return
    read_tool = read_tools[0]
    citation = client.cite(read_tool.name, hits[0].locator, hits[0].digest)
    if citation.verified:
        checks.append(Check(f"citation:{read_tool.name}", 1, "pass", citation.reason))
    else:
        checks.append(Check(f"citation:{read_tool.name}", 1, "fail", citation.reason))


def run_conformance(spec: SourceSpec) -> Report:
    """Run every applicable check against one source and return the report."""
    if not spec.declarations:
        return Report((Check("declarations", 0, "fail", "no tools declared"),), 0, 0)
    client = SourceClient(spec.declarations, spec.call, spec.budget)
    checks: list[Check] = [Check("declarations", 0, "pass",
                                 f"{len(spec.declarations)} tool(s) declared")]
    exact: Fetched | None = None
    read_tools = [d for d in spec.declarations if d.operation == "read"]
    for decl in spec.declarations:
        if decl.operation == "search":
            found = _probe_search(client, decl, spec, checks)
            exact = exact or found
        elif decl.operation in ("catalogue", "query", "scan"):
            _probe_other(client, decl, spec, checks)
    _citation(client, exact, read_tools, checks)
    declared = max(d.level for d in spec.declarations)
    verified = declared
    for check in checks:
        if check.status == "fail":
            verified = min(verified, max(check.level - 1, 0))
    return Report(tuple(checks), declared, verified)


def load_spec(target: str) -> SourceSpec:
    """Import `module:function` and call it to get a SourceSpec."""
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        raise ContractError("bad_target", "target must look like package.module:function")
    factory = getattr(importlib.import_module(module_name), attr)
    spec = factory()
    if not isinstance(spec, SourceSpec):
        raise ContractError("bad_target", f"{target} did not return a SourceSpec")
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m organ.source.conformance",
                                     description="Run the rebar.source/v1 conformance kit.")
    parser.add_argument("target", help="module:function that returns a SourceSpec")
    args = parser.parse_args(argv)
    report = run_conformance(load_spec(args.target))
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
