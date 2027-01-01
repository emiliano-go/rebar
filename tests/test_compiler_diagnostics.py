"""Tests for structured multi-language compiler/typechecker diagnostics."""
from __future__ import annotations

from organ.graph.compiler_diagnostics import (
    CompilerDiagnostic,
    commit_diagnostics_to_graph,
    parse_compiler_diagnostics,
)
from organ.graph.turn_graph import TurnGraph


def test_python_mypy_and_ruff_and_pyright() -> None:
    out = "\n".join(
        [
            'app/service.py:12:5: error: Incompatible return value type (got "str", expected "int") [return-value]',
            "app/service.py:3:1: F401 `os` imported but unused",
            "app/client.py:20:9 - error: Argument of type 'str' cannot be assigned (reportArgumentType)",
        ]
    )
    diags = parse_compiler_diagnostics(out)
    assert len(diags) == 3

    d0, d1, d2 = diags
    assert d0 == CompilerDiagnostic(
        language="python",
        tool="mypy",
        file="app/service.py",
        lineno=12,
        col=5,
        code="return-value",
        message='Incompatible return value type (got "str", expected "int")',
        severity="error",
    )
    assert d1 == CompilerDiagnostic(
        language="python",
        tool="ruff",
        file="app/service.py",
        lineno=3,
        col=1,
        code="F401",
        message="`os` imported but unused",
        severity="error",
    )
    assert d2 == CompilerDiagnostic(
        language="python",
        tool="pyright",
        file="app/client.py",
        lineno=20,
        col=9,
        code="reportArgumentType",
        message="Argument of type 'str' cannot be assigned",
        severity="error",
    )


def test_rust_rustc_multiline() -> None:
    out = "\n".join(
        [
            "error[E0308]: mismatched types",
            "  --> src/lib.rs:42:9",
            "   |",
            "42 |     let x: i32 = \"hello\";",
            "   |                  ^^^^^^^ expected `i32`, found `&str`",
            "",
            "warning[dead_code]: function `helper` is never used",
            "  --> src/lib.rs:10:4",
        ]
    )
    diags = parse_compiler_diagnostics(out)
    assert len(diags) == 2
    assert diags[0] == CompilerDiagnostic(
        language="rust",
        tool="rustc",
        file="src/lib.rs",
        lineno=42,
        col=9,
        code="E0308",
        message="mismatched types",
        severity="error",
    )
    assert diags[1] == CompilerDiagnostic(
        language="rust",
        tool="rustc",
        file="src/lib.rs",
        lineno=10,
        col=4,
        code="dead_code",
        message="function `helper` is never used",
        severity="warning",
    )


def test_typescript_tsc() -> None:
    out = "src/app.ts(10,5): error TS2322: Type 'string' is not assignable to type 'number'."
    diags = parse_compiler_diagnostics(out)
    assert diags == [
        CompilerDiagnostic(
            language="typescript",
            tool="tsc",
            file="src/app.ts",
            lineno=10,
            col=5,
            code="TS2322",
            message="Type 'string' is not assignable to type 'number'.",
            severity="error",
        )
    ]


def test_go_vet_and_build() -> None:
    out = "\n".join(
        [
            "# example.com/mod",
            "./main.go:15:2: undefined: foo",
            "./util.go:8:10: cannot use x (variable of type string) as int value",
        ]
    )
    diags = parse_compiler_diagnostics(out)
    assert len(diags) == 2
    assert diags[0] == CompilerDiagnostic(
        language="go",
        tool="go",
        file="./main.go",
        lineno=15,
        col=2,
        code="",
        message="undefined: foo",
        severity="error",
    )
    assert diags[1].file == "./util.go"
    assert diags[1].lineno == 8
    assert diags[1].col == 10
    assert diags[1].language == "go"


def test_c_and_cpp_gcc_clang() -> None:
    out = "\n".join(
        [
            "main.c:8:12: error: expected ';' before 'return'",
            "engine.cpp:25:7: warning: unused variable 'count' [-Wunused-variable]",
        ]
    )
    diags = parse_compiler_diagnostics(out)
    assert len(diags) == 2
    assert diags[0] == CompilerDiagnostic(
        language="c",
        tool="gcc",
        file="main.c",
        lineno=8,
        col=12,
        code="",
        message="expected ';' before 'return'",
        severity="error",
    )
    assert diags[1] == CompilerDiagnostic(
        language="cpp",
        tool="g++",
        file="engine.cpp",
        lineno=25,
        col=7,
        code="-Wunused-variable",
        message="unused variable 'count'",
        severity="warning",
    )


def test_commit_diagnostics_to_graph_errors_and_clean() -> None:
    graph = TurnGraph()
    req_id = graph.request("compile project")

    ok, node_ids, diags = commit_diagnostics_to_graph(
        "src/app.ts(10,5): error TS2322: Type 'string' is not assignable to type 'number'.",
        graph,
        for_=req_id,
    )
    assert ok is False
    assert len(node_ids) == 1
    assert len(diags) == 1
    nodes = graph.nodes()
    miss_node = nodes[node_ids[0]]
    assert miss_node["kind"] == "miss"
    assert miss_node["for"] == req_id
    assert miss_node["data"]["code"] == "TS2322"
    assert miss_node["data"]["file"] == "src/app.ts"

    clean_ok, clean_ids, clean_diags = commit_diagnostics_to_graph(
        "Compiling crate v0.1.0\nFinished dev [unoptimized + debuginfo] target(s) in 0.42s\n",
        graph,
        language="rust",
        tool="cargo",
        for_=req_id,
    )
    assert clean_ok is True
    assert len(clean_ids) == 1
    assert clean_diags == []
    ev_node = graph.nodes()[clean_ids[0]]
    assert ev_node["kind"] == "evidence"
    assert ev_node["data"]["status"] == "done"
    assert ev_node["data"]["diagnostics"] == []
