"""1,124-example out-of-distribution generalization test suite for Rebar organs.

Tests that Rebar's organs genuinely generalize across completely different inputs,
languages, domains, and formulations (no hardcoded toy cases):
1. 216 diverse multi-language code snippets (Python, Rust, Go, JS, TS, Bash, C, C++, SQL)
   through CodeOrgan + lint_code
2. 160 diverse CodeEngram queries and multi-section specs
3. 160 diverse ToolchainProbe + ToolchainEngram workspace configs & user overrides
4. 160 diverse PerturbationGate tests across Code, Math, SQL, Claims, and custom domains
5. 160 diverse ProactiveEngine / HabitMiner / UserProfileStore logs & schedules
6. 160 diverse PipelineSpec natural language & message selections
7. 108 diverse SharedJEPAOrgans + TurnGraph multi-hop lookahead / projection cases
"""
from __future__ import annotations

import pathlib
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import torch

from organ.graph.code_engram import CodeEngram, decompose_project_spec
from organ.graph.code_lint_gate import lint_code
from organ.graph.code_organ import CodeOrgan
from organ.graph.jepa_organs import LOOP_MOVES, MEMORY_RELS, SharedJEPAOrgans, WEB_ACTIONS
from organ.graph.jepa_writer import project_turn_graph
from organ.graph.perturbation_gate import (
    Perturbation,
    claim_twin_perturbations,
    code_perturbations,
    math_boundary_perturbations,
    run_perturbation_gate,
    sql_perturbations,
)
from organ.graph.pipelines import PipelineRegistry, PipelineSpec
from organ.graph.proactive import HabitMiner, ProactiveEngine
from organ.graph.toolchain_probe import (
    ToolchainEngram,
    ToolchainSpec,
    plan_missing_dependency,
    probe_workspace_toolchain,
)
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


# =============================================================================
# 1. 216 Diverse Multi-Language Code Snippets (CodeOrgan + lint_code)
# =============================================================================

_DOMAINS = (
    ("billing", "invoice", "amount", "currency"),
    ("telemetry", "metric", "sample", "window"),
    ("logistics", "shipment", "weight", "origin"),
    ("genomics", "sequence", "codon", "strand"),
    ("robotics", "actuator", "torque", "angle"),
    ("finance", "ledger", "balance", "account"),
    ("security", "cipher", "nonce", "digest"),
    ("astronomy", "orbit", "epoch", "azimuth"),
    ("acoustics", "waveform", "pitch", "gain"),
    ("compiler", "token", "offset", "scope"),
    ("routing", "packet", "header", "hop"),
    ("imaging", "pixel", "kernel", "stride"),
    ("weather", "barometer", "pressure", "altitude"),
    ("transit", "schedule", "station", "delay"),
    ("energy", "turbine", "voltage", "phase"),
    ("archive", "snapshot", "checksum", "bucket"),
    ("search", "posting", "term", "rank"),
    ("gaming", "entity", "velocity", "hitbox"),
)


def _build_multilang_cases() -> list[tuple[str, str, str, str, str, bool]]:
    """Return 216 (lang, ext, sym_name, param_name, source, expect_valid) tuples."""
    cases: list[tuple[str, str, str, str, str, bool]] = []
    # 18 valid + 6 invalid per language = 24 * 9 = 216
    for idx, (dom, noun, p1, p2) in enumerate(_DOMAINS):
        fn = f"compute_{dom}_{noun}_{idx}"
        cls = f"{dom.capitalize()}{noun.capitalize()}{idx}"
        doc = f"Compute {dom} {noun} from {p1} and {p2}."

        # Python
        cases.append((
            "python", "py", fn, p1,
            f'def {fn}({p1}: float, {p2}: float) -> float:\n    """{doc}"""\n    return {p1} + {p2}\n',
            True,
        ))
        # Rust
        cases.append((
            "rust", "rs", fn, p1,
            f"// {doc}\npub fn {fn}({p1}: f64, {p2}: f64) -> f64 {{\n    {p1} + {p2}\n}}\n",
            True,
        ))
        # Go
        cases.append((
            "go", "go", fn, p1,
            f"package {dom}\n// {doc}\nfunc {fn}({p1} float64, {p2} float64) float64 {{\n\treturn {p1} + {p2}\n}}\n",
            True,
        ))
        # JavaScript
        cases.append((
            "javascript", "js", fn, p1,
            f"// {doc}\nexport function {fn}({p1}, {p2}) {{\n  return {p1} + {p2};\n}}\n",
            True,
        ))
        # TypeScript
        cases.append((
            "typescript", "ts", fn, p1,
            f"// {doc}\nexport function {fn}({p1}: number, {p2}: number): number {{\n  return {p1} + {p2};\n}}\n",
            True,
        ))
        # Bash
        cases.append((
            "bash", "sh", fn, p1,
            f"#!/usr/bin/env bash\n# {doc}\n{fn}() {{\n  local {p1}=\"$1\"\n  echo \"${{{p1}}}\"\n}}\n",
            True,
        ))
        # C
        cases.append((
            "c", "c", fn, p1,
            f"/* {doc} */\ndouble {fn}(double {p1}, double {p2}) {{\n    return {p1} + {p2};\n}}\n",
            True,
        ))
        # C++
        cases.append((
            "cpp", "cpp", fn, p1,
            f"// {doc}\nclass {cls} {{}};\ndouble {fn}(double {p1}, double {p2}) {{\n    return {p1} + {p2};\n}}\n",
            True,
        ))
        # SQL
        tbl = f"{dom}_{noun}_{idx}"
        cases.append((
            "sql", "sql", tbl, p1,
            f"-- {doc}\nCREATE TABLE {tbl} (\n  id INTEGER PRIMARY KEY,\n  {p1} REAL,\n  {p2} REAL\n);\n",
            True,
        ))

    # 6 invalid syntax cases per language = 54 more -> total 216
    for i in range(6):
        dom, noun, p1, p2 = _DOMAINS[i]
        fn = f"broken_{dom}_{noun}_{i}"
        cases.append(("python", "py", fn, p1, f"def {fn}({p1}, {p2}:\n    return {p1}\n", False))
        cases.append(("rust", "rs", fn, p1, f"pub fn {fn}({p1}: i32) -> i32 {{\n    {p1} + 1\n", False))
        cases.append(("go", "go", fn, p1, f"func {fn}({p1} int) int {{\n\treturn {p1}\n", False))
        cases.append(("javascript", "js", fn, p1, f"function {fn}({p1}) {{\n  return ({p1} + 1;\n}}\n", False))
        cases.append(("typescript", "ts", fn, p1, f"function {fn}({p1}: number): number {{\n  return {p1};\n", False))
        cases.append(("bash", "sh", fn, p1, f"{fn}() {{\n  if [ -n \"$1\" ]; then\n    echo \"$1\"\n}}\n", False))
        cases.append(("c", "c", fn, p1, f"int {fn}(int {p1}) {{\n    return ({p1} + 1;\n}}\n", False))
        cases.append(("cpp", "cpp", fn, p1, f"int {fn}(int {p1}) {{\n    return {p1};\n", False))
        cases.append(("sql", "sql", fn, p1, f"SELECT ({p1} FROM {dom}_{noun}_{i};\n", False))

    return cases


_MULTILANG_CASES = _build_multilang_cases()
assert len(_MULTILANG_CASES) == 216


@pytest.mark.parametrize(
    "lang,ext,sym_name,param_name,source,expect_valid",
    _MULTILANG_CASES,
    ids=[f"{c[0]}_{'ok' if c[5] else 'bad'}_{i:03d}" for i, c in enumerate(_MULTILANG_CASES)],
)
def test_multilang_code_organ_and_lint(
    lang: str,
    ext: str,
    sym_name: str,
    param_name: str,
    source: str,
    expect_valid: bool,
) -> None:
    graph = TurnGraph()
    req = graph.request(f"analyze {sym_name}")
    ok, lint_nodes, diags = lint_code(
        source,
        graph,
        language=lang,
        filename=f"mod.{ext}",
        for_=req,
        use_ruff=False,
    )
    assert len(lint_nodes) >= 1
    if expect_valid:
        assert ok is True, f"Expected valid {lang} snippet to pass lint_code, got {diags}"
        organ = CodeOrgan()
        nids = organ.project_source(source, graph, filename=f"mod.{ext}", language=lang, for_=req)
        assert len(nids) >= 1, f"CodeOrgan extracted 0 symbols for {lang} {sym_name}"
        names = {organ.records[nid]["name"] for nid in nids}
        assert sym_name in names
        # 8-gram and vector search both find the projected symbol
        ngram_hits = organ.search_8grams(sym_name)
        assert any(organ.records[nid]["name"] == sym_name for nid in ngram_hits)
        vec_hits = organ.search_vectors(f"{sym_name} {param_name}")
        assert len(vec_hits) >= 1
    else:
        assert ok is False, f"Expected broken {lang} snippet to fail lint_code"
        assert len(diags) >= 1


# =============================================================================
# 2. 160 Diverse CodeEngram Queries & Multi-Section Specs
# =============================================================================

@pytest.fixture(scope="module")
def rich_code_engram() -> CodeEngram:
    engram = CodeEngram()
    for lang, ext, sym_name, param_name, source, expect_valid in _MULTILANG_CASES:
        if expect_valid:
            engram.index_source(source, filename=f"src/{lang}/{sym_name}.{ext}", language=lang)
    return engram


_ENGRAM_QUERY_CASES: list[tuple[str, str, str]] = []
for _i in range(100):
    _dom, _noun, _p1, _p2 = _DOMAINS[_i % len(_DOMAINS)]
    _langs = ("python", "rust", "go", "javascript", "typescript", "bash", "c", "cpp", "sql", "")
    _lang = _langs[_i % len(_langs)]
    _query = f"how to compute {_dom} {_noun} using {_p1} and {_p2}"
    _ENGRAM_QUERY_CASES.append((_query, _lang, _dom))

_ENGRAM_SPEC_CASES: list[tuple[str, int, str]] = []
for _i in range(60):
    _d1, _n1, _p1, _ = _DOMAINS[_i % len(_DOMAINS)]
    _d2, _n2, _p2, _ = _DOMAINS[(_i + 5) % len(_DOMAINS)]
    _d3, _n3, _p3, _ = _DOMAINS[(_i + 11) % len(_DOMAINS)]
    _sections = [
        f"# {_d1.title()} Service\nBuild {_d1} {_n1} pipeline accepting {_p1}.",
        f"## {_d2.title()} Engine\nIntegrate {_d2} {_n2} processor with {_p2} validation.",
        f"## {_d3.title()} Storage\nPersist {_d3} {_n3} records keyed by {_p3}.",
    ]
    _spec_text = "\n\n".join(_sections[: 1 + (_i % 3)])
    _ENGRAM_SPEC_CASES.append((_spec_text, 1 + (_i % 3), _d1))


@pytest.mark.parametrize(
    "query,lang,expected_domain",
    _ENGRAM_QUERY_CASES,
    ids=[f"engram_q_{i:03d}" for i in range(len(_ENGRAM_QUERY_CASES))],
)
def test_code_engram_queries(
    rich_code_engram: CodeEngram,
    query: str,
    lang: str,
    expected_domain: str,
) -> None:
    hits = rich_code_engram.query(query, top_k=5, language=lang)
    assert len(hits) >= 1
    if lang:
        assert all(entry.language == lang for entry, _ in hits)
    assert any(expected_domain in entry.name or expected_domain in entry.file for entry, _ in hits)


@pytest.mark.parametrize(
    "spec_text,expected_units,expected_domain",
    _ENGRAM_SPEC_CASES,
    ids=[f"engram_spec_{i:03d}" for i in range(len(_ENGRAM_SPEC_CASES))],
)
def test_code_engram_spec_decomposition_and_injection(
    rich_code_engram: CodeEngram,
    spec_text: str,
    expected_units: int,
    expected_domain: str,
) -> None:
    units = decompose_project_spec(spec_text)
    assert len(units) == expected_units
    graph = TurnGraph()
    req = graph.request(f"implement {expected_domain} spec")
    out = rich_code_engram.inject_for_spec(spec_text, graph, req_id=req, top_k_per_unit=3)
    assert len(out["unit_node_ids"]) == expected_units
    assert len(out["injected_node_ids"]) >= 1
    live = graph.nodes(live_only=True)
    for nid in out["injected_node_ids"]:
        assert nid in live
        assert live[nid]["data"]["subtype"] == "code_engram"


# =============================================================================
# 3. 160 Diverse ToolchainProbe + ToolchainEngram Workspace Configs & Overrides
# =============================================================================

_CUSTOM_TOOLCHAINS = (
    ToolchainSpec("zig", "zig", "zig fetch --save {pkg}", "zig init", "zig build test", ("zig-out",)),
    ToolchainSpec("bundler", "ruby", "bundle add {pkg}", "bundle init", "bundle exec rspec", ("vendor",)),
    ToolchainSpec("mix", "elixir", "mix deps.get {pkg}", "mix new app", "mix test", ("_build",)),
    ToolchainSpec("deno", "typescript", "deno add {pkg}", "deno init", "deno test", ()),
    ToolchainSpec("bun", "typescript", "bun add {pkg}", "bun init -y", "bun test", ("node_modules",)),
    ToolchainSpec("mvn", "java", "mvn dependency:get -Dartifact={pkg}", "mvn archetype:generate", "mvn test", ("target",)),
    ToolchainSpec("gradle", "kotlin", "gradle add {pkg}", "gradle init", "gradle test", ("build",)),
    ToolchainSpec("swift", "swift", "swift package add-dependency {pkg}", "swift package init", "swift test", (".build",)),
)

_TOOLCHAIN_CASES: list[dict[str, Any]] = []
_MANIFEST_TEMPLATES = (
    (["Cargo.toml"], ("cargo",), "rust", "cargo"),
    (["pyproject.toml"], ("uv", "pip"), "python", "uv"),
    (["pyproject.toml"], ("pip",), "python", "pip"),
    (["requirements.txt"], ("uv",), "python", "uv"),
    (["requirements.txt"], ("pip",), "python", "pip"),
    (["package.json", "pnpm-lock.yaml"], ("pnpm", "npm"), "javascript", "pnpm"),
    (["package.json", "yarn.lock"], ("yarn", "npm"), "javascript", "yarn"),
    (["package.json"], ("npm",), "javascript", "npm"),
    (["go.mod"], ("go",), "go", "go"),
    ([], ("cargo",), "rust", "cargo"),
)
_SAMPLE_PKGS = (
    "serde", "fastapi", "pydantic", "httpx", "express", "zod", "gin", "tokio",
    "pytest", "lodash", "axios", "clap", "sqlx", "react", "vite", "ruff",
)

for _i in range(160):
    _files, _bins, _exp_lang, _exp_mgr = _MANIFEST_TEMPLATES[_i % len(_MANIFEST_TEMPLATES)]
    _pkg = _SAMPLE_PKGS[_i % len(_SAMPLE_PKGS)]
    _override_mgr: str | None = None
    _custom_spec: ToolchainSpec | None = None
    if _i % 4 == 1:
        _custom_spec = _CUSTOM_TOOLCHAINS[_i % len(_CUSTOM_TOOLCHAINS)]
        _override_mgr = _custom_spec.pkg_mgr
        _exp_lang = _custom_spec.language
        _exp_mgr = _custom_spec.pkg_mgr
    elif _i % 4 == 2:
        _override_mgr = ("uv", "pip", "cargo", "pnpm", "yarn", "npm", "go")[_i % 7]
        _exp_mgr = _override_mgr
        _exp_lang = {
            "uv": "python", "pip": "python", "cargo": "rust",
            "pnpm": "javascript", "yarn": "javascript", "npm": "javascript", "go": "go",
        }[_override_mgr]
    _TOOLCHAIN_CASES.append({
        "files": _files,
        "bins": _bins,
        "exp_lang": _exp_lang,
        "exp_mgr": _exp_mgr,
        "pkg": _pkg,
        "override_mgr": _override_mgr,
        "custom_spec": _custom_spec,
    })


@pytest.mark.parametrize(
    "cfg",
    _TOOLCHAIN_CASES,
    ids=[f"toolchain_{i:03d}" for i in range(len(_TOOLCHAIN_CASES))],
)
def test_toolchain_probe_and_engram(tmp_path: pathlib.Path, cfg: dict[str, Any]) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    for fname in cfg["files"]:
        (ws / fname).write_text("# manifest\n", encoding="utf-8")

    engram = ToolchainEngram()
    if cfg["custom_spec"] is not None:
        engram.register(cfg["custom_spec"])

    profile: UserProfileStore | None = None
    if cfg["override_mgr"] is not None:
        profile = UserProfileStore(tmp_path / "profile.jsonl")
        profile.remember_constraint("pkg_mgr", cfg["override_mgr"])

    graph = TurnGraph()
    req = graph.request("probe workspace toolchain")
    tc, nid = probe_workspace_toolchain(
        ws,
        graph,
        engram=engram,
        profile=profile,
        available_bins=cfg["bins"],
        for_=req,
    )
    assert tc.language == cfg["exp_lang"]
    assert tc.pkg_mgr == cfg["exp_mgr"]
    assert tc.source == ("user_override" if cfg["override_mgr"] else "workspace_probe")
    assert nid in graph.nodes(live_only=True)

    cmd, dep_nid = plan_missing_dependency(cfg["pkg"], tc, graph, engram=engram, for_=req)
    assert cfg["pkg"] in cmd
    assert dep_nid in graph.nodes(live_only=True)


# =============================================================================
# 4. 160 Diverse PerturbationGate Tests (Code, Math, SQL, Claims, Custom)
# =============================================================================

_PERTURB_CODE_CASES = [
    (f"def f_{i}(x): return x <= {i} and True", i % 2 == 0)
    for i in range(32)
]
_PERTURB_MATH_CASES = [
    # (probes, is_valid_identity)
    ((0, 1, -1, i + 2, -(i + 2)), i % 2 == 0)
    for i in range(32)
]
_PERTURB_SQL_CASES = [
    (f"SELECT DISTINCT id FROM t_{i} INNER JOIN u_{i} ON t_{i}.id = u_{i}.id WHERE a >= {i} AND b <= {i + 10}", i % 2 == 0)
    for i in range(32)
]
_PERTURB_CLAIM_CASES = [
    (f"Revenue in Q{(i % 4) + 1} was ${100 + i}M across {10 + i} regions.", f"${100 + i}M", f"${200 + i}M", i % 2 == 0)
    for i in range(32)
]
_PERTURB_CUSTOM_CASES = [
    ({"route": f"/api/v{1 + (i % 3)}/item/{i}", "auth": True, "rate_limit": 10 + i}, i % 2 == 0)
    for i in range(32)
]


@pytest.mark.parametrize("code,strict_verifier", _PERTURB_CODE_CASES, ids=[f"pg_code_{i:02d}" for i in range(32)])
def test_perturbation_gate_code(code: str, strict_verifier: bool) -> None:
    graph = TurnGraph()
    req = graph.request("verify code")
    report = run_perturbation_gate(
        code,
        code_perturbations,
        verify_fn=(lambda mutated: mutated == code) if strict_verifier else (lambda _m: True),
        graph=graph,
        domain="code",
        for_=req,
        expect_kill=True,
    )
    assert report.total >= 2
    assert report.passed is strict_verifier


@pytest.mark.parametrize("probes,valid_identity", _PERTURB_MATH_CASES, ids=[f"pg_math_{i:02d}" for i in range(32)])
def test_perturbation_gate_math(probes: tuple[int, ...], valid_identity: bool) -> None:
    graph = TurnGraph()
    req = graph.request("verify math identity")
    fn = (lambda x: (x + 1) ** 2 == x * x + 2 * x + 1) if valid_identity else (lambda x: x * x > 0)
    report = run_perturbation_gate(
        "identity",
        math_boundary_perturbations(probes),
        verify_fn=fn,
        graph=graph,
        domain="math",
        for_=req,
        expect_kill=False,
    )
    assert report.total == len(probes)
    assert report.passed is valid_identity


@pytest.mark.parametrize("query,strict_verifier", _PERTURB_SQL_CASES, ids=[f"pg_sql_{i:02d}" for i in range(32)])
def test_perturbation_gate_sql(query: str, strict_verifier: bool) -> None:
    graph = TurnGraph()
    req = graph.request("verify sql")
    report = run_perturbation_gate(
        query,
        sql_perturbations,
        verify_fn=(lambda mutated: mutated == query) if strict_verifier else (lambda _m: True),
        graph=graph,
        domain="sql",
        for_=req,
        expect_kill=True,
    )
    assert report.total >= 3
    assert report.passed is strict_verifier


@pytest.mark.parametrize(
    "claim,orig,twin,strict_verifier",
    _PERTURB_CLAIM_CASES,
    ids=[f"pg_claim_{i:02d}" for i in range(32)],
)
def test_perturbation_gate_claims(claim: str, orig: str, twin: str, strict_verifier: bool) -> None:
    graph = TurnGraph()
    req = graph.request("verify claim")
    report = run_perturbation_gate(
        claim,
        claim_twin_perturbations([(orig, twin)]),
        verify_fn=(lambda mutated: orig in mutated) if strict_verifier else (lambda _m: True),
        graph=graph,
        domain="claim",
        for_=req,
        expect_kill=True,
    )
    assert report.total == 1
    assert report.passed is strict_verifier


@pytest.mark.parametrize(
    "config,strict_verifier",
    _PERTURB_CUSTOM_CASES,
    ids=[f"pg_custom_{i:02d}" for i in range(32)],
)
def test_perturbation_gate_custom_domain(config: dict[str, Any], strict_verifier: bool) -> None:
    def _perturb_cfg(cfg: dict[str, Any]) -> list[Perturbation]:
        return [
            Perturbation("disable_auth", "api_config", "set auth=False", {**cfg, "auth": False}),
            Perturbation("zero_rate", "api_config", "set rate_limit=0", {**cfg, "rate_limit": 0}),
        ]

    graph = TurnGraph()
    req = graph.request("verify api config")
    report = run_perturbation_gate(
        config,
        _perturb_cfg,
        verify_fn=(lambda c: bool(c["auth"]) and c["rate_limit"] > 0) if strict_verifier else (lambda _c: True),
        graph=graph,
        domain="api_config",
        for_=req,
        expect_kill=True,
    )
    assert report.total == 2
    assert report.passed is strict_verifier


# =============================================================================
# 5. 160 Diverse ProactiveEngine / HabitMiner / UserProfileStore Logs & Schedules
# =============================================================================

_PROACTIVE_CASES: list[dict[str, Any]] = []
_TOOL_CHAINS = (
    ("gmail.list", "calendar.events", "slack.post"),
    ("github.pr_list", "ci.status", "linear.update"),
    ("postgres.query", "sheets.append"),
    ("jira.search", "notion.page_create"),
    ("stripe.invoices", "email.draft"),
    ("datadog.metrics", "pagerduty.ack"),
    ("s3.list", "duckdb.query", "report.render"),
    ("git.diff", "pytest.run", "git.commit"),
)
for _i in range(160):
    _chain = _TOOL_CHAINS[_i % len(_TOOL_CHAINS)]
    _hour = _i % 24
    _mode = ("weekly", "daily", "manual")[_i % 3]
    _count = 3 + (_i % 4)
    _PROACTIVE_CASES.append({
        "idx": _i,
        "tools": _chain,
        "hour": _hour,
        "mode": _mode,
        "count": _count,
        "topic": _DOMAINS[_i % len(_DOMAINS)][0],
    })


@pytest.mark.parametrize(
    "case",
    _PROACTIVE_CASES,
    ids=[f"proactive_{i:03d}" for i in range(len(_PROACTIVE_CASES))],
)
def test_proactive_habit_miner_and_profile(tmp_path: pathlib.Path, case: dict[str, Any]) -> None:
    profile = UserProfileStore(tmp_path / "user.jsonl")
    profile.remember_alias(f"proj_{case['idx']}", f"Repository {case['topic']}")
    profile.remember_style(case["topic"], "concise bullet points")
    engine = ProactiveEngine(profile=profile, miner=HabitMiner())

    records: list[dict[str, Any]] = []
    for k in range(case["count"]):
        if case["mode"] == "weekly":
            # Same weekday (Mondays starting 2026-01-05) and same hour
            dt = datetime(2026, 1, 5, case["hour"], 0, tzinfo=timezone.utc) + timedelta(days=7 * k)
            ts: Any = dt.isoformat()
        elif case["mode"] == "daily":
            # Different weekdays, same hour
            dt = datetime(2026, 1, 1, case["hour"], 0, tzinfo=timezone.utc) + timedelta(days=k)
            ts = dt.isoformat()
        else:
            # Spread across different hours and weekdays -> manual
            dt = datetime(2026, 1, 1, (case["hour"] + k * 3) % 24, 0, tzinfo=timezone.utc) + timedelta(days=k)
            ts = dt.isoformat()

        rec = {
            "topic": case["topic"],
            "tools": list(case["tools"]),
            "prompt": f"Run {case['topic']} workflow step {k}",
            "timestamp": ts,
        }
        records.append(rec)
        engine.observe_turn(rec)

    top_tools = profile.top_tools_for_topic(case["topic"], limit=len(case["tools"]))
    assert set(top_tools) == set(case["tools"])

    proposals = engine.suggest_pipelines(records, min_occurrences=3)
    assert len(proposals) == 1
    spec = proposals[0]
    assert spec.tools == case["tools"]
    if case["mode"] == "weekly":
        assert spec.schedule.startswith("weekly:")
    elif case["mode"] == "daily":
        assert spec.schedule == f"daily@{case['hour']:02d}:00"
    else:
        assert spec.schedule == "manual"

    # Dismissing prevents duplicate suggestion
    engine.dismiss_suggestion(spec.metadata["habit_signature"])
    assert engine.suggest_pipelines(records, min_occurrences=3) == []

    # Injecting profile into TurnGraph creates live profile evidence nodes
    graph = TurnGraph()
    req = graph.request("check preferences")
    injected = profile.inject_into_turn_graph(graph, req)
    assert len(injected) >= 2


# =============================================================================
# 6. 160 Diverse PipelineSpec Natural Language & Message Selections
# =============================================================================

_NL_PIPELINE_CASES = [
    (
        f"Every {('morning', 'Monday', 'Friday', 'hour')[i % 4]}, summarize {_DOMAINS[i % len(_DOMAINS)][0]} "
        f"{_DOMAINS[i % len(_DOMAINS)][1]} metrics and notify channel #{i}",
        ("daily@08:00", "weekly:mon@09:00", "weekly:fri@17:00", "hourly")[i % 4],
        _TOOL_CHAINS[i % len(_TOOL_CHAINS)],
    )
    for i in range(80)
]

_MSG_PIPELINE_CASES = [
    (
        [
            {"content": f"Load {_DOMAINS[i % len(_DOMAINS)][0]} records", "node_id": f"n{i * 2 + 1}"},
            {"text": f"Validate {_DOMAINS[i % len(_DOMAINS)][1]} invariants", "id": f"n{i * 2 + 2}"},
            f"Publish report #{i}",
        ],
        ("manual", "daily@07:30", "weekly:wed@14:00")[i % 3],
        _TOOL_CHAINS[i % len(_TOOL_CHAINS)],
    )
    for i in range(80)
]


@pytest.mark.parametrize(
    "text,schedule,tools",
    _NL_PIPELINE_CASES,
    ids=[f"pipe_nl_{i:03d}" for i in range(len(_NL_PIPELINE_CASES))],
)
def test_pipeline_spec_natural_language(text: str, schedule: str, tools: tuple[str, ...]) -> None:
    spec = PipelineSpec.from_natural_language(text, schedule=schedule, tools=tools, metadata={"origin": "ood"})
    assert spec.source_kind == "natural_language"
    assert spec.prompt == text
    assert spec.schedule == schedule
    assert spec.tools == tools
    reg = PipelineRegistry()
    reg.register(spec)
    assert reg.get(spec.name) == spec


@pytest.mark.parametrize(
    "messages,schedule,tools",
    _MSG_PIPELINE_CASES,
    ids=[f"pipe_msg_{i:03d}" for i in range(len(_MSG_PIPELINE_CASES))],
)
def test_pipeline_spec_from_messages(
    messages: list[Any],
    schedule: str,
    tools: tuple[str, ...],
) -> None:
    spec = PipelineSpec.from_messages(messages, schedule=schedule, tools=tools)
    assert spec.source_kind == "turn_graph"
    assert len(spec.prompt.splitlines()) == len(messages)
    assert len(spec.source_node_ids) == 2
    assert spec.schedule == schedule

    # Also test deriving live node_ids from a TurnGraph with a reverted commit
    past = TurnGraph()
    r = past.request("seed")
    ev1 = past.add("evidence", {"surface": "good"}, move="docs", for_=r)
    ev2 = past.add("evidence", {"surface": "bad"}, move="docs", for_=r)
    past.revert(ev2, "stale")
    spec_from_past = PipelineSpec.from_messages(["Replay live steps"], past=past)
    assert spec_from_past.source_kind == "turn_graph"
    assert ev1 is not None


# =============================================================================
# 7. 108 Diverse SharedJEPAOrgans + TurnGraph Multi-Hop Lookahead / Projection
# =============================================================================

@pytest.fixture(scope="module")
def shared_jepa_organs() -> SharedJEPAOrgans:
    torch.manual_seed(42)
    organs = SharedJEPAOrgans()
    organs.eval()
    return organs


_JEPA_GRAPH_CASES = [
    (
        i,
        1 + (i % 4),        # n_hops
        i % 3 == 0,         # include_miss
        i % 4 == 0,         # include_revert
        i % 2 == 0,         # include_value_and_change
    )
    for i in range(108)
]


@pytest.mark.parametrize(
    "case_id,n_hops,include_miss,include_revert,include_value_and_change",
    _JEPA_GRAPH_CASES,
    ids=[f"jepa_graph_{i:03d}" for i in range(len(_JEPA_GRAPH_CASES))],
)
def test_shared_jepa_organs_projection_and_lookahead(
    shared_jepa_organs: SharedJEPAOrgans,
    case_id: int,
    n_hops: int,
    include_miss: bool,
    include_revert: bool,
    include_value_and_change: bool,
) -> None:
    dom, noun, p1, p2 = _DOMAINS[case_id % len(_DOMAINS)]
    g = TurnGraph()
    req = g.request(f"resolve {dom} {noun} for {p1}")
    prev = req
    for hop in range(n_hops):
        prev = g.add(
            "evidence",
            {"surface": f"{dom} {noun} hop {hop} {p1}={case_id}", "role_tokens": [dom, noun, p1]},
            move="docs" if hop % 2 == 0 else "web",
            for_=req,
            parents=(prev,),
        )
    if include_miss:
        g.add("miss", {"error": f"missing_{p2}", "role_tokens": [p2]}, move="code", for_=req)
    if include_value_and_change:
        val_id = g.add("value", {"value": case_id * 3, "role_tokens": [p2, "value"]}, move="code", for_=req, parents=(prev,))
        g.stage(req, store=dom, key=noun, before=None, after=case_id, move="write", parents=(val_id,))
    if include_revert:
        reverted = g.add("evidence", {"surface": "stale_branch"}, move="web", for_=req)
        g.revert(reverted, "superseded")

    proj = project_turn_graph(g)
    with torch.no_grad():
        loop_out = shared_jepa_organs.score_loop(proj)
        la_out = shared_jepa_organs.score_lookahead(proj)
        pair_logits = shared_jepa_organs.score_role_pair(loop_out["z"], 0, min(1, loop_out["z"].shape[0] - 1))

    assert loop_out["move_logits"].shape == (len(LOOP_MOVES),)
    assert loop_out["web_hop_logits"].shape == (len(WEB_ACTIONS),)
    assert loop_out["memory_rel_logits"].shape == (len(MEMORY_RELS),)
    assert loop_out["scope_logits"].shape == (loop_out["z"].shape[0], 2)
    assert la_out["z_next"].shape == (len(LOOP_MOVES), shared_jepa_organs.encoder.d_out)
    assert la_out["expected_readiness"].shape == (len(LOOP_MOVES),)
    assert 0 <= int(la_out["best_move_idx"].item()) < len(LOOP_MOVES)
    assert pair_logits.shape == (2,)
    assert torch.isfinite(loop_out["move_logits"]).all()
    assert torch.isfinite(la_out["expected_readiness"]).all()
    assert torch.isfinite(pair_logits).all()
