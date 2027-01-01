"""7,000-example (1,000 per organ) generalization test suite for Rebar organs.

Tests that Rebar's 7 core organs genuinely generalize across 1,000 procedurally
varied, out-of-distribution examples per organ (7,000 total):
1. CodeOrgan + lint_code: 1,000 diverse snippets across all 9 languages
   (Python, Rust, Go, JS, TS, Bash, C, C++, SQL; valid & broken syntax).
2. CodeEngram: 1,000 diverse symbol queries (600) & multi-section spec
   injections (400).
3. ToolchainProbe + ToolchainEngram: 1,000 diverse workspace configs, manifests,
   available binaries, custom specs, and user overrides.
4. PerturbationGate: 1,000 diverse perturbation checks across Code (200),
   Math (200), SQL (200), Claims (200), and custom domains (200).
5. ProactiveEngine + HabitMiner + UserProfileStore: 1,000 diverse turn logs,
   schedules, aliases, styles, affinities, and dismissals.
6. PipelineSpec: 1,000 diverse natural-language (500) & message-selection (500)
   pipelines with provenance.
7. AmbiguityGate + ContractPlanner: 1,000 diverse MCP schemas (250), graph
   collisions (250), score margins (250), and multi-module contracts (250).
"""
from __future__ import annotations

import pathlib
import random
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from organ.graph.ambiguity_gate import AmbiguityGate
from organ.graph.code_engram import CodeEngram, decompose_project_spec
from organ.graph.code_lint_gate import lint_code
from organ.graph.code_organ import CodeOrgan
from organ.graph.contract_planner import ContractPlanner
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


_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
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
    ("health", "vital", "pulse", "oxygen"),
    ("retail", "catalog", "price", "sku"),
    ("agriculture", "sensor", "moisture", "ph"),
    ("aviation", "flight", "airspeed", "heading"),
    ("maritime", "vessel", "draft", "bearing"),
    ("mining", "ore", "grade", "tonnage"),
    ("textile", "loom", "tension", "thread"),
    ("optics", "lens", "focal", "aperture"),
    ("thermal", "boiler", "kelvin", "flux"),
    ("hydrology", "basin", "flow", "depth"),
    ("geology", "stratum", "dip", "strike"),
    ("chemistry", "reagent", "molarity", "yield"),
    ("quantum", "qubit", "amplitude", "phase_q"),
    ("audio", "mixer", "decibel", "pan"),
    ("video", "frame", "bitrate", "codec"),
    ("storage", "block", "sector", "parity"),
    ("network", "socket", "latency", "jitter"),
    ("payments", "payout", "fee", "settlement"),
)

_VERBS = ("compute", "evaluate", "estimate", "transform", "aggregate", "normalize", "score", "resolve")
_OPS = ("+", "-", "*")


# =============================================================================
# 1. 1,000 Diverse Multi-Language Code Snippets (CodeOrgan + lint_code)
# =============================================================================

_LANG_SPECS: tuple[tuple[str, str], ...] = (
    ("python", "py"),
    ("rust", "rs"),
    ("go", "go"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("bash", "sh"),
    ("c", "c"),
    ("cpp", "cpp"),
    ("sql", "sql"),
)


def _build_1000_multilang_cases() -> list[tuple[str, str, str, str, str, bool]]:
    rng = random.Random(20270101)
    cases: list[tuple[str, str, str, str, str, bool]] = []
    for i in range(1000):
        lang, ext = _LANG_SPECS[i % len(_LANG_SPECS)]
        dom, noun, p1, p2 = _DOMAINS[i % len(_DOMAINS)]
        verb = _VERBS[(i // len(_LANG_SPECS)) % len(_VERBS)]
        op = _OPS[rng.randrange(len(_OPS))]
        expect_valid = (i % 4) != 3  # 750 valid, 250 broken
        fn = f"{verb}_{dom}_{noun}_{i}"
        cls = f"{dom.capitalize()}{noun.capitalize()}{i}"
        tbl = f"{dom}_{noun}_{i}"
        doc = f"{verb.capitalize()} {dom} {noun} from {p1} and {p2} (#{i})."

        if expect_valid:
            if lang == "python":
                src = f'def {fn}({p1}: float, {p2}: float) -> float:\n    """{doc}"""\n    return {p1} {op} {p2}\n'
                sym = fn
            elif lang == "rust":
                src = f"// {doc}\npub fn {fn}({p1}: f64, {p2}: f64) -> f64 {{\n    {p1} {op} {p2}\n}}\n"
                sym = fn
            elif lang == "go":
                src = f"package {dom}\n// {doc}\nfunc {fn}({p1} float64, {p2} float64) float64 {{\n\treturn {p1} {op} {p2}\n}}\n"
                sym = fn
            elif lang == "javascript":
                src = f"// {doc}\nexport function {fn}({p1}, {p2}) {{\n  return {p1} {op} {p2};\n}}\n"
                sym = fn
            elif lang == "typescript":
                src = f"// {doc}\nexport function {fn}({p1}: number, {p2}: number): number {{\n  return {p1} {op} {p2};\n}}\n"
                sym = fn
            elif lang == "bash":
                src = f'#!/usr/bin/env bash\n# {doc}\n{fn}() {{\n  local {p1}="$1"\n  local {p2}="$2"\n  echo "${{{p1}}}:${{{p2}}}"\n}}\n'
                sym = fn
            elif lang == "c":
                src = f"/* {doc} */\ndouble {fn}(double {p1}, double {p2}) {{\n    return {p1} {op} {p2};\n}}\n"
                sym = fn
            elif lang == "cpp":
                src = f"// {doc}\nclass {cls} {{}};\ndouble {fn}(double {p1}, double {p2}) {{\n    return {p1} {op} {p2};\n}}\n"
                sym = fn
            else:  # sql
                src = f"-- {doc}\nCREATE TABLE {tbl} (\n  id INTEGER PRIMARY KEY,\n  {p1} REAL,\n  {p2} REAL\n);\n"
                sym = tbl
        else:
            sym = fn if lang != "sql" else tbl
            if lang == "python":
                src = f"def {fn}({p1}, {p2}:\n    return {p1} {op} {p2}\n"
            elif lang == "rust":
                src = f"pub fn {fn}({p1}: i32) -> i32 {{\n    {p1} {op} 1\n"
            elif lang == "go":
                src = f"func {fn}({p1} int) int {{\n\treturn {p1}\n"
            elif lang == "javascript":
                src = f"function {fn}({p1}) {{\n  return ({p1} {op} 1;\n}}\n"
            elif lang == "typescript":
                src = f"function {fn}({p1}: number): number {{\n  return {p1};\n"
            elif lang == "bash":
                src = f'{fn}() {{\n  if [ -n "$1" ]; then\n    echo "$1"\n}}\n'
            elif lang == "c":
                src = f"int {fn}(int {p1}) {{\n    return ({p1} {op} 1;\n}}\n"
            elif lang == "cpp":
                src = f"int {fn}(int {p1}) {{\n    return {p1};\n"
            else:  # sql
                src = f"SELECT ({p1} FROM {tbl};\n"

        cases.append((lang, ext, sym, p1, src, expect_valid))
    return cases


_MULTILANG_1000 = _build_1000_multilang_cases()
assert len(_MULTILANG_1000) == 1000


@pytest.mark.parametrize(
    "lang,ext,sym_name,param_name,source,expect_valid",
    _MULTILANG_1000,
    ids=[f"code_{c[0]}_{'ok' if c[5] else 'bad'}_{i:04d}" for i, c in enumerate(_MULTILANG_1000)],
)
def test_organ1_code_organ_and_lint_1000(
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
        assert len(nids) >= 1
        names = {organ.records[nid]["name"] for nid in nids}
        assert sym_name in names
        ngram_hits = organ.search_8grams(sym_name)
        assert any(organ.records[nid]["name"] == sym_name for nid in ngram_hits)
        vec_hits = organ.search_vectors(f"{sym_name} {param_name}")
        assert len(vec_hits) >= 1
    else:
        assert ok is False, f"Expected broken {lang} snippet to fail lint_code"
        assert len(diags) >= 1


# =============================================================================
# 2. 1,000 Diverse CodeEngram Queries (600) & Multi-Section Spec Injections (400)
# =============================================================================

@pytest.fixture(scope="module")
def rich_code_engram_1000() -> CodeEngram:
    engram = CodeEngram()
    # Index 1 valid snippet per (domain, language) = 36 * 9 = 324 symbols
    for i, (dom, noun, p1, p2) in enumerate(_DOMAINS):
        for lang, ext in _LANG_SPECS:
            fn = f"compute_{dom}_{noun}_{lang}"
            if lang == "python":
                src = f"def {fn}({p1}: float, {p2}: float) -> float:\n    return {p1} + {p2}\n"
            elif lang == "rust":
                src = f"pub fn {fn}({p1}: f64, {p2}: f64) -> f64 {{ {p1} + {p2} }}\n"
            elif lang == "go":
                src = f"package {dom}\nfunc {fn}({p1} float64, {p2} float64) float64 {{ return {p1} + {p2} }}\n"
            elif lang == "javascript":
                src = f"export function {fn}({p1}, {p2}) {{ return {p1} + {p2}; }}\n"
            elif lang == "typescript":
                src = f"export function {fn}({p1}: number, {p2}: number): number {{ return {p1} + {p2}; }}\n"
            elif lang == "bash":
                src = f'{fn}() {{ echo "$1 $2"; }}\n'
            elif lang == "c":
                src = f"double {fn}(double {p1}, double {p2}) {{ return {p1} + {p2}; }}\n"
            elif lang == "cpp":
                src = f"double {fn}(double {p1}, double {p2}) {{ return {p1} + {p2}; }}\n"
            else:
                src = f"CREATE TABLE {dom}_{noun}_tbl (id INT, {p1} REAL, {p2} REAL);\n"
            engram.index_source(src, filename=f"src/{lang}/{dom}_{noun}.{ext}", language=lang)
    return engram


_ENGRAM_QUERY_600: list[tuple[str, str, str]] = []
_QUERY_TEMPLATES = (
    "how to compute {dom} {noun} using {p1} and {p2}",
    "find {dom} {noun} implementation with {p1}",
    "{dom} {noun} calculation for {p2}",
    "lookup symbol for {dom} {noun} ({p1}, {p2})",
)
_ENGRAM_LANGS = ("python", "rust", "go", "javascript", "typescript", "bash", "c", "cpp", "sql", "")
for _i in range(600):
    _dom, _noun, _p1, _p2 = _DOMAINS[_i % len(_DOMAINS)]
    _lang = _ENGRAM_LANGS[_i % len(_ENGRAM_LANGS)]
    _tpl = _QUERY_TEMPLATES[_i % len(_QUERY_TEMPLATES)]
    _ENGRAM_QUERY_600.append((_tpl.format(dom=_dom, noun=_noun, p1=_p1, p2=_p2), _lang, _dom))

_ENGRAM_SPEC_400: list[tuple[str, int, str]] = []
for _i in range(400):
    _n_sec = 1 + (_i % 4)
    _secs = []
    _first_dom = _DOMAINS[_i % len(_DOMAINS)][0]
    for _k in range(_n_sec):
        _d, _n, _p1, _p2 = _DOMAINS[(_i + _k * 7) % len(_DOMAINS)]
        _hdr = "#" if _k == 0 else "##"
        _secs.append(f"{_hdr} {_d.title()} {_n.title()} Module {_k}\nImplement {_d} {_n} using {_p1} and {_p2}.")
    _ENGRAM_SPEC_400.append(("\n\n".join(_secs), _n_sec, _first_dom))

assert len(_ENGRAM_QUERY_600) + len(_ENGRAM_SPEC_400) == 1000


@pytest.mark.parametrize(
    "query,lang,expected_domain",
    _ENGRAM_QUERY_600,
    ids=[f"engram_q_{i:04d}" for i in range(len(_ENGRAM_QUERY_600))],
)
def test_organ2_code_engram_queries_600(
    rich_code_engram_1000: CodeEngram,
    query: str,
    lang: str,
    expected_domain: str,
) -> None:
    hits = rich_code_engram_1000.query(query, top_k=5, language=lang)
    assert len(hits) >= 1
    if lang:
        assert all(entry.language == lang for entry, _ in hits)
    assert any(expected_domain in entry.name or expected_domain in entry.file for entry, _ in hits)


@pytest.mark.parametrize(
    "spec_text,expected_units,expected_domain",
    _ENGRAM_SPEC_400,
    ids=[f"engram_spec_{i:04d}" for i in range(len(_ENGRAM_SPEC_400))],
)
def test_organ2_code_engram_specs_400(
    rich_code_engram_1000: CodeEngram,
    spec_text: str,
    expected_units: int,
    expected_domain: str,
) -> None:
    units = decompose_project_spec(spec_text)
    assert len(units) == expected_units
    graph = TurnGraph()
    req = graph.request(f"implement {expected_domain} spec")
    out = rich_code_engram_1000.inject_for_spec(spec_text, graph, req_id=req, top_k_per_unit=2)
    assert len(out["unit_node_ids"]) == expected_units
    assert len(out["injected_node_ids"]) >= 1
    live = graph.nodes(live_only=True)
    for nid in out["injected_node_ids"]:
        assert nid in live
        assert live[nid]["data"]["subtype"] == "code_engram"


# =============================================================================
# 3. 1,000 Diverse ToolchainProbe + ToolchainEngram Configs & Overrides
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
    ToolchainSpec("poetry", "python", "poetry add {pkg}", "poetry init -n", "poetry run pytest", (".venv",)),
    ToolchainSpec("cabal", "haskell", "cabal install {pkg}", "cabal init", "cabal test", ("dist-newstyle",)),
    ToolchainSpec("rebar3", "erlang", "rebar3 get-deps {pkg}", "rebar3 new app", "rebar3 eunit", ("_build",)),
    ToolchainSpec("dotnet", "csharp", "dotnet add package {pkg}", "dotnet new console", "dotnet test", ("bin", "obj")),
)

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
    "numpy", "polars", "redis", "grpc", "protobuf", "opentelemetry", "duckdb", "rayon",
)

_TOOLCHAIN_1000: list[dict[str, Any]] = []
_BUILTIN_MGRS = ("uv", "pip", "cargo", "pnpm", "yarn", "npm", "go")
_MGR_LANG = {
    "uv": "python", "pip": "python", "cargo": "rust",
    "pnpm": "javascript", "yarn": "javascript", "npm": "javascript", "go": "go",
}
for _i in range(1000):
    _files, _bins, _exp_lang, _exp_mgr = _MANIFEST_TEMPLATES[_i % len(_MANIFEST_TEMPLATES)]
    _pkg = f"{_SAMPLE_PKGS[_i % len(_SAMPLE_PKGS)]}-{_i % 10}"
    _override_mgr: str | None = None
    _custom_spec: ToolchainSpec | None = None
    if _i % 4 == 1:
        _custom_spec = _CUSTOM_TOOLCHAINS[_i % len(_CUSTOM_TOOLCHAINS)]
        _override_mgr = _custom_spec.pkg_mgr
        _exp_lang = _custom_spec.language
        _exp_mgr = _custom_spec.pkg_mgr
    elif _i % 4 == 2:
        _override_mgr = _BUILTIN_MGRS[_i % len(_BUILTIN_MGRS)]
        _exp_mgr = _override_mgr
        _exp_lang = _MGR_LANG[_override_mgr]
    _TOOLCHAIN_1000.append({
        "files": _files,
        "bins": _bins,
        "exp_lang": _exp_lang,
        "exp_mgr": _exp_mgr,
        "pkg": _pkg,
        "override_mgr": _override_mgr,
        "custom_spec": _custom_spec,
    })

assert len(_TOOLCHAIN_1000) == 1000


@pytest.mark.parametrize(
    "cfg",
    _TOOLCHAIN_1000,
    ids=[f"toolchain_{i:04d}" for i in range(len(_TOOLCHAIN_1000))],
)
def test_organ3_toolchain_probe_and_engram_1000(tmp_path: pathlib.Path, cfg: dict[str, Any]) -> None:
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
# 4. 1,000 Diverse PerturbationGate Checks (Code, Math, SQL, Claims, Custom)
# =============================================================================

_PG_CODE_200 = [
    (f"def check_{_DOMAINS[i % len(_DOMAINS)][0]}_{i}(x, y): return x <= {i + 1} and y >= 0 and True", i % 2 == 0)
    for i in range(200)
]
_PG_MATH_200 = [
    ((0, 1, -1, i + 2, -(i + 2), i * 3 + 1), i % 2 == 0)
    for i in range(200)
]
_PG_SQL_200 = [
    (
        f"SELECT DISTINCT id, {_DOMAINS[i % len(_DOMAINS)][2]} FROM t_{i} "
        f"INNER JOIN u_{i} ON t_{i}.id = u_{i}.id WHERE a >= {i} AND b <= {i + 50}",
        i % 2 == 0,
    )
    for i in range(200)
]
_PG_CLAIM_200 = [
    (
        f"{_DOMAINS[i % len(_DOMAINS)][0].title()} {_DOMAINS[i % len(_DOMAINS)][1]} in Q{(i % 4) + 1} "
        f"was ${100 + i}M across {5 + (i % 40)} regions.",
        f"${100 + i}M",
        f"${500 + i}M",
        i % 2 == 0,
    )
    for i in range(200)
]
_PG_CUSTOM_200 = [
    (
        {
            "route": f"/api/v{1 + (i % 4)}/{_DOMAINS[i % len(_DOMAINS)][0]}/{i}",
            "auth": True,
            "rate_limit": 10 + i,
            "tls": True,
        },
        i % 2 == 0,
    )
    for i in range(200)
]

assert len(_PG_CODE_200) + len(_PG_MATH_200) + len(_PG_SQL_200) + len(_PG_CLAIM_200) + len(_PG_CUSTOM_200) == 1000


@pytest.mark.parametrize("code,strict_verifier", _PG_CODE_200, ids=[f"pg_code_{i:03d}" for i in range(200)])
def test_organ4_perturbation_code_200(code: str, strict_verifier: bool) -> None:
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


@pytest.mark.parametrize("probes,valid_identity", _PG_MATH_200, ids=[f"pg_math_{i:03d}" for i in range(200)])
def test_organ4_perturbation_math_200(probes: tuple[int, ...], valid_identity: bool) -> None:
    graph = TurnGraph()
    req = graph.request("verify math identity")
    fn = (lambda x: (x + 2) ** 2 == x * x + 4 * x + 4) if valid_identity else (lambda x: x * x > 0)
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


@pytest.mark.parametrize("query,strict_verifier", _PG_SQL_200, ids=[f"pg_sql_{i:03d}" for i in range(200)])
def test_organ4_perturbation_sql_200(query: str, strict_verifier: bool) -> None:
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
    _PG_CLAIM_200,
    ids=[f"pg_claim_{i:03d}" for i in range(200)],
)
def test_organ4_perturbation_claims_200(claim: str, orig: str, twin: str, strict_verifier: bool) -> None:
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
    _PG_CUSTOM_200,
    ids=[f"pg_custom_{i:03d}" for i in range(200)],
)
def test_organ4_perturbation_custom_200(config: dict[str, Any], strict_verifier: bool) -> None:
    def _perturb_cfg(cfg: dict[str, Any]) -> list[Perturbation]:
        return [
            Perturbation("disable_auth", "api_config", "set auth=False", {**cfg, "auth": False}),
            Perturbation("zero_rate", "api_config", "set rate_limit=0", {**cfg, "rate_limit": 0}),
            Perturbation("disable_tls", "api_config", "set tls=False", {**cfg, "tls": False}),
        ]

    graph = TurnGraph()
    req = graph.request("verify api config")
    report = run_perturbation_gate(
        config,
        _perturb_cfg,
        verify_fn=(
            (lambda c: bool(c["auth"]) and c["rate_limit"] > 0 and bool(c["tls"]))
            if strict_verifier
            else (lambda _c: True)
        ),
        graph=graph,
        domain="api_config",
        for_=req,
        expect_kill=True,
    )
    assert report.total == 3
    assert report.passed is strict_verifier


# =============================================================================
# 5. 1,000 Diverse ProactiveEngine + HabitMiner + UserProfileStore Cases
# =============================================================================

_TOOL_CHAINS = (
    ("gmail.list", "calendar.events", "slack.post"),
    ("github.pr_list", "ci.status", "linear.update"),
    ("postgres.query", "sheets.append"),
    ("jira.search", "notion.page_create"),
    ("stripe.invoices", "email.draft"),
    ("datadog.metrics", "pagerduty.ack"),
    ("s3.list", "duckdb.query", "report.render"),
    ("git.diff", "pytest.run", "git.commit"),
    ("slack.search", "docs.summarize"),
    ("bigquery.run", "tableau.refresh", "email.send"),
)

_STYLES = ("concise bullet points", "executive summary", "markdown table", "json payload", "step-by-step")

_PROACTIVE_1000: list[dict[str, Any]] = []
for _i in range(1000):
    _PROACTIVE_1000.append({
        "idx": _i,
        "tools": _TOOL_CHAINS[_i % len(_TOOL_CHAINS)],
        "hour": _i % 24,
        "weekday_offset": _i % 7,
        "mode": ("weekly", "daily", "manual")[_i % 3],
        "count": 3 + (_i % 4),
        "topic": _DOMAINS[_i % len(_DOMAINS)][0],
        "style": _STYLES[_i % len(_STYLES)],
    })

assert len(_PROACTIVE_1000) == 1000


@pytest.mark.parametrize(
    "case",
    _PROACTIVE_1000,
    ids=[f"proactive_{i:04d}" for i in range(len(_PROACTIVE_1000))],
)
def test_organ5_proactive_habit_miner_and_profile_1000(tmp_path: pathlib.Path, case: dict[str, Any]) -> None:
    profile = UserProfileStore(tmp_path / "user.jsonl")
    profile.remember_alias(f"proj_{case['idx']}", f"Repository {case['topic']}")
    profile.remember_style(case["topic"], case["style"])
    engine = ProactiveEngine(profile=profile, miner=HabitMiner())

    records: list[dict[str, Any]] = []
    base_day = datetime(2026, 1, 5, case["hour"], 0, tzinfo=timezone.utc) + timedelta(days=case["weekday_offset"])
    for k in range(case["count"]):
        if case["mode"] == "weekly":
            dt = base_day + timedelta(days=7 * k)
        elif case["mode"] == "daily":
            dt = base_day + timedelta(days=k)
        else:
            dt = (base_day + timedelta(days=k)).replace(hour=(case["hour"] + k * 3) % 24)

        rec = {
            "topic": case["topic"],
            "tools": list(case["tools"]),
            "prompt": f"Run {case['topic']} workflow step {k}",
            "timestamp": dt.isoformat(),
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

    engine.dismiss_suggestion(spec.metadata["habit_signature"])
    assert engine.suggest_pipelines(records, min_occurrences=3) == []

    graph = TurnGraph()
    req = graph.request("check preferences")
    injected = profile.inject_into_turn_graph(graph, req)
    assert len(injected) >= 2


# =============================================================================
# 6. 1,000 Diverse PipelineSpec Natural-Language (500) & Message-Selection (500)
# =============================================================================

_NL_PIPELINE_500 = [
    (
        f"Every {('morning', 'Monday', 'Friday', 'hour', 'evening')[i % 5]}, "
        f"{_VERBS[i % len(_VERBS)]} {_DOMAINS[i % len(_DOMAINS)][0]} "
        f"{_DOMAINS[i % len(_DOMAINS)][1]} metrics and notify channel #{i}",
        ("daily@08:00", "weekly:mon@09:00", "weekly:fri@17:00", "hourly", "daily@19:00")[i % 5],
        _TOOL_CHAINS[i % len(_TOOL_CHAINS)],
    )
    for i in range(500)
]

_MSG_PIPELINE_500 = [
    (
        [
            {"content": f"Load {_DOMAINS[i % len(_DOMAINS)][0]} records", "node_id": f"n{i * 3 + 1}"},
            {"text": f"Validate {_DOMAINS[i % len(_DOMAINS)][1]} invariants", "id": f"n{i * 3 + 2}"},
            f"Publish report #{i}",
        ],
        ("manual", "daily@07:30", "weekly:wed@14:00", "hourly")[i % 4],
        _TOOL_CHAINS[i % len(_TOOL_CHAINS)],
    )
    for i in range(500)
]

assert len(_NL_PIPELINE_500) + len(_MSG_PIPELINE_500) == 1000


@pytest.mark.parametrize(
    "text,schedule,tools",
    _NL_PIPELINE_500,
    ids=[f"pipe_nl_{i:04d}" for i in range(len(_NL_PIPELINE_500))],
)
def test_organ6_pipeline_spec_natural_language_500(text: str, schedule: str, tools: tuple[str, ...]) -> None:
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
    _MSG_PIPELINE_500,
    ids=[f"pipe_msg_{i:04d}" for i in range(len(_MSG_PIPELINE_500))],
)
def test_organ6_pipeline_spec_from_messages_500(
    messages: list[Any],
    schedule: str,
    tools: tuple[str, ...],
) -> None:
    spec = PipelineSpec.from_messages(messages, schedule=schedule, tools=tools)
    assert spec.source_kind == "turn_graph"
    assert len(spec.prompt.splitlines()) == len(messages)
    assert len(spec.source_node_ids) == 2
    assert spec.schedule == schedule

    past = TurnGraph()
    r = past.request("seed")
    ev1 = past.add("evidence", {"surface": "good"}, move="docs", for_=r)
    ev2 = past.add("evidence", {"surface": "bad"}, move="docs", for_=r)
    past.revert(ev2, "stale")
    spec_from_past = PipelineSpec.from_messages(["Replay live steps"], past=past)
    assert spec_from_past.source_kind == "turn_graph"
    assert ev1 is not None


# =============================================================================
# 7. 1,000 Diverse AmbiguityGate (750) + ContractPlanner (250) Cases
# =============================================================================

_AMB_MCP_250 = [
    (
        f"{_DOMAINS[i % len(_DOMAINS)][0]}.{_VERBS[i % len(_VERBS)]}",
        _DOMAINS[i % len(_DOMAINS)][2],
        _DOMAINS[i % len(_DOMAINS)][3],
        i % 3 == 0,  # all_provided
        (f"opt_a_{i}", f"opt_b_{i}") if i % 2 == 0 else (),
    )
    for i in range(250)
]

_AMB_COLLISION_250 = [
    (
        f"{_DOMAINS[i % len(_DOMAINS)][0]}_{_DOMAINS[i % len(_DOMAINS)][1]}_{i}",
        (f"cand_only_{i}",) if i % 4 == 0 else tuple(f"cand_{k}_{i}" for k in range(2 + (i % 3))),
    )
    for i in range(250)
]

_AMB_MARGIN_250 = [
    (
        f"route_{_DOMAINS[i % len(_DOMAINS)][0]}_{i}",
        {"move_a": 0.85, "move_b": 0.40, "move_c": 0.10}
        if i % 3 == 0
        else {"move_a": 0.52, "move_b": 0.48, "move_c": 0.10},
        i % 3 != 0,  # expect_ambiguous
    )
    for i in range(250)
]

_CONTRACT_LANGS = ("python", "rust", "go", "javascript", "typescript")
_CONTRACT_250: list[tuple[int, str, str, str, str, str, bool]] = []
for _i in range(250):
    _dom, _noun, _p1, _p2 = _DOMAINS[_i % len(_DOMAINS)]
    _lang = _CONTRACT_LANGS[_i % len(_CONTRACT_LANGS)]
    _expect_pass = (_i % 3) != 2  # ~2/3 valid, ~1/3 contract violation
    _CONTRACT_250.append((_i, _lang, _dom, _noun, _p1, _p2, _expect_pass))

assert len(_AMB_MCP_250) + len(_AMB_COLLISION_250) + len(_AMB_MARGIN_250) + len(_CONTRACT_250) == 1000


@pytest.mark.parametrize(
    "tool_name,p1,p2,all_provided,enum_opts",
    _AMB_MCP_250,
    ids=[f"amb_mcp_{i:03d}" for i in range(len(_AMB_MCP_250))],
)
def test_organ7_ambiguity_mcp_schema_250(
    tmp_path: pathlib.Path,
    tool_name: str,
    p1: str,
    p2: str,
    all_provided: bool,
    enum_opts: tuple[str, ...],
) -> None:
    profile = UserProfileStore(tmp_path / "amb.jsonl")
    gate = AmbiguityGate(profile)
    schema = {
        "required": [p1, p2],
        "properties": {
            p1: {"type": "string", "description": f"primary {p1}"},
            p2: {"type": "string", **({"enum": list(enum_opts)} if enum_opts else {})},
        },
    }
    provided = {p1: "v1", p2: "v2"} if all_provided else {p1: "v1"}
    g = TurnGraph()
    req = g.request(f"call {tool_name}")
    res = gate.check_mcp_schema(tool_name, schema, provided, g, for_=req)
    if all_provided:
        assert not res.is_ambiguous
        assert res.clarifying_question is None
    else:
        assert res.is_ambiguous
        assert len(res.unresolved) == 1
        item = res.unresolved[0]
        assert item.kind == "missing_schema_param"
        chosen = enum_opts[0] if enum_opts else "resolved_val"
        gate.resolve_and_remember(item.key, chosen, g, for_=req)
        res2 = gate.check_mcp_schema(tool_name, schema, provided, g, for_=req)
        assert not res2.is_ambiguous
        assert res2.resolved_from_profile[p2] == chosen


@pytest.mark.parametrize(
    "slot_key,candidates",
    _AMB_COLLISION_250,
    ids=[f"amb_col_{i:03d}" for i in range(len(_AMB_COLLISION_250))],
)
def test_organ7_ambiguity_graph_collision_250(
    tmp_path: pathlib.Path,
    slot_key: str,
    candidates: tuple[str, ...],
) -> None:
    profile = UserProfileStore(tmp_path / "col.jsonl")
    gate = AmbiguityGate(profile)
    g = TurnGraph()
    req = g.request(f"resolve {slot_key}")
    res = gate.check_graph_collision(slot_key, candidates, g, for_=req)
    if len(candidates) <= 1:
        assert not res.is_ambiguous
    else:
        assert res.is_ambiguous
        item = res.unresolved[0]
        assert item.kind == "graph_collision"
        gate.resolve_and_remember(item.key, candidates[1], g, for_=req)
        res2 = gate.check_graph_collision(slot_key, candidates, g, for_=req)
        assert not res2.is_ambiguous
        assert res2.resolved_from_profile[slot_key] == candidates[1]


@pytest.mark.parametrize(
    "decision_key,scores,expect_ambiguous",
    _AMB_MARGIN_250,
    ids=[f"amb_mgn_{i:03d}" for i in range(len(_AMB_MARGIN_250))],
)
def test_organ7_ambiguity_score_margin_250(
    tmp_path: pathlib.Path,
    decision_key: str,
    scores: dict[str, float],
    expect_ambiguous: bool,
) -> None:
    profile = UserProfileStore(tmp_path / "mgn.jsonl")
    gate = AmbiguityGate(profile)
    g = TurnGraph()
    req = g.request(f"score {decision_key}")
    res = gate.check_score_margin(decision_key, scores, g, min_margin=0.15, for_=req)
    assert res.is_ambiguous is expect_ambiguous
    if expect_ambiguous:
        item = res.unresolved[0]
        assert item.kind == "low_score_margin"
        gate.resolve_and_remember(item.key, "move_b", g, for_=req)
        res2 = gate.check_score_margin(decision_key, scores, g, min_margin=0.15, for_=req)
        assert not res2.is_ambiguous
        assert res2.resolved_from_profile[decision_key] == "move_b"


@pytest.mark.parametrize(
    "idx,lang,dom,noun,p1,p2,expect_pass",
    _CONTRACT_250,
    ids=[f"contract_{c[1]}_{'ok' if c[6] else 'bad'}_{c[0]:03d}" for c in _CONTRACT_250],
)
def test_organ7_contract_planner_250(
    idx: int,
    lang: str,
    dom: str,
    noun: str,
    p1: str,
    p2: str,
    expect_pass: bool,
) -> None:
    fn_core = f"core_{dom}_{idx}"
    fn_svc = f"serve_{noun}_{idx}"
    spec_text = (
        f"# {dom.title()} Core\n"
        f"module: {dom}_core\n"
        f"language: {lang}\n"
        f"exports: {fn_core}({p1}, {p2})\n\n"
        f"# {noun.title()} Service\n"
        f"module: {noun}_service\n"
        f"language: {lang}\n"
        f"depends: {dom}_core\n"
        f"exports: {fn_svc}({p1})\n"
    )
    planner = ContractPlanner()
    g = TurnGraph()
    req = g.request(f"plan {dom} {noun}")
    plan = planner.plan_contracts(spec_text, g, for_node=req)
    assert len(plan.contracts) == 2
    assert plan.execution_order == (f"{dom}_core", f"{noun}_service")

    core_contract = plan.contracts[0]
    if expect_pass:
        if lang == "python":
            src = f"def {fn_core}({p1}, {p2}):\n    return {p1}\n"
        elif lang == "rust":
            src = f"pub fn {fn_core}({p1}: i32, {p2}: i32) -> i32 {{ {p1} }}\n"
        elif lang == "go":
            src = f"package {dom}\nfunc {fn_core}({p1} int, {p2} int) int {{ return {p1} }}\n"
        elif lang == "javascript":
            src = f"export function {fn_core}({p1}, {p2}) {{ return {p1}; }}\n"
        else:
            src = f"export function {fn_core}({p1}: number, {p2}: number): number {{ return {p1}; }}\n"
    else:
        # Deliberately omit the required exported symbol
        if lang == "python":
            src = f"def other_fn({p1}):\n    return {p1}\n"
        elif lang == "rust":
            src = f"pub fn other_fn({p1}: i32) -> i32 {{ {p1} }}\n"
        elif lang == "go":
            src = f"package {dom}\nfunc other_fn({p1} int) int {{ return {p1} }}\n"
        elif lang == "javascript":
            src = f"export function other_fn({p1}) {{ return {p1}; }}\n"
        else:
            src = f"export function other_fn({p1}: number): number {{ return {p1}; }}\n"

    ver = planner.verify_module_code(core_contract, src, g, for_node=req)
    assert ver.passed is expect_pass
    if expect_pass:
        assert fn_core in ver.matched_symbols
        assert ver.violations == ()
    else:
        assert len(ver.violations) >= 1
        assert ver.violations[0].reason == "missing_symbol"
