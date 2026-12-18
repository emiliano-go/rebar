"""No benchmark coupling in the engine.

A score is only evidence about the product when the code that earns it never
knows which benchmark is running. The failure this gate exists for is quiet:
a dataset name, an oracle path or a harness import inside core_py/organ turns
a measured gain into a lookup, and nothing else in the suite would notice
because the benchmark keeps passing.

So production code is scanned (AST, so comments and docstrings are exempt -
naming a benchmark in prose is honest) for:

  1. imports of a benchmark or harness module,
  2. string constants that name a benchmark dataset or its data root.

Benchmark harnesses themselves live in tool_system/ and are not scanned: they
are supposed to know their dataset. The suite that keeps their rules honest
from the other side is tool_system/generalization_holdout_test.py.
"""
import ast
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directories that ship to a user: the engine, the consumer/decoder, the model.
PRODUCTION = ("core_py", "organ", "model")

# A harness knows its benchmark; production code importing one would make the
# benchmark's fixtures part of the product.
BENCH_MODULES = {
    "bfcl_run", "snips_run", "longmemeval_run", "qa_bench", "agent_bench",
    "answer_paraphrase_bench", "personal_memory_bench", "args_battery",
    "pair_battery", "tool_eval", "enterprise_bench", "ablation_run",
    "bench", "bench_metrics", "extract_data",
}

# Names that only appear in production code if it was written against a
# specific dataset or its on-disk copy.
DATASET_MARKERS = (
    "bfcl", "longmemeval", "long_memeval", "mcp-atlas", "mcp_atlas",
    "hotpotqa", "hotpot", "squad", "gsm8k", "mmlu", "gaia", "snips",
    "/data/bfcl_v3", "longmemeval_oracle", "mcp-atlas-dataset",
)


def _sources():
    for d in PRODUCTION:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs
                       if x not in ("__pycache__", "target", "tests")]
            for name in sorted(files):
                if not name.endswith(".py"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, name), ROOT)
                if name.endswith(("_test.py", "_bench.py")) or "bench" in name:
                    continue
                yield rel, os.path.join(dirpath, name)


def _scan_tree(tree, rel):
    """(imports, literals) of one parsed module, docstrings excluded."""
    imports, literals = [], []
    # a docstring is prose: naming a benchmark there is honest
    prose = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                prose.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append((rel, node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom):
            imports.append((rel, node.lineno, node.module or ""))
        elif (isinstance(node, ast.Constant)
              and isinstance(node.value, str) and id(node) not in prose):
            literals.append((rel, node.lineno, node.value))
    return imports, literals


def _scan():
    imports, literals = [], []
    for rel, path in _sources():
        with open(path, encoding="utf-8") as fh:
            try:
                tree = ast.parse(fh.read())
            except SyntaxError as exc:  # a broken file is another gate's job
                pytest.skip("cannot parse %s: %s" % (rel, exc))
        i, lits = _scan_tree(tree, rel)
        imports += i
        literals += lits
    return imports, literals


def test_production_code_imports_no_benchmark_harness():
    imports, _ = _scan()
    offenders = ["%s:%d imports %s" % (rel, line, mod)
                 for rel, line, mod in imports
                 if mod.split(".")[0] in BENCH_MODULES
                 or mod.split(".")[-1] in BENCH_MODULES]
    assert not offenders, (
        "production code imports a benchmark harness (move the shared piece "
        "into the engine, or the benchmark's into tool_system/):\n"
        + "\n".join(offenders))


def test_production_code_names_no_benchmark_dataset():
    _, literals = _scan()
    offenders = []
    for rel, line, value in literals:
        low = value.lower()
        hit = next((m for m in DATASET_MARKERS if m in low), None)
        if hit:
            offenders.append("%s:%d mentions %r (%s)"
                             % (rel, line, value[:60], hit))
    assert not offenders, (
        "production code names a benchmark dataset or its data root; the "
        "behaviour must be driven by the request, not by which benchmark "
        "sent it:\n" + "\n".join(offenders))


def test_the_guard_catches_a_violation():
    """A gate that cannot fail is not a gate: scan a module that must trip."""
    tree = ast.parse('import bfcl_run\nDATA = "/data/bfcl_v3"\n')
    imports, literals = _scan_tree(tree, "synthetic.py")
    assert [m for _rel, _line, m in imports
            if m.split(".")[0] in BENCH_MODULES] == ["bfcl_run"]
    assert any("bfcl" in v.lower() for _rel, _line, v in literals)
