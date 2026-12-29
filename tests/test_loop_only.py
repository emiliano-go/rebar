"""Organs must be reached through loop moves, not imported directly by serving code.

The scan covers serving-side Python under tool_system/ and core_py/ (excluding
loop_moves itself, fixtures, and tool_system *_test.py scripts). Imports of
organ.graph are allowed because the graph loop is the orchestration layer.

KNOWN is the explicit migration baseline: remove entries as organs get their
own moves; any new organ import fails.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOTS = ('tool_system', 'core_py')

KNOWN = Counter()

def _serving_files():
    for base in ROOTS:
        for path in sorted((ROOT / base).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("tool_system/loop_moves/"):
                continue
            if rel.startswith("tool_system/fixtures/") or rel.startswith("core_py/fixtures/"):
                continue
            if rel.endswith("_test.py"):
                continue
            yield path, rel


def _organ_imports(path: Path, rel: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "organ" or name.startswith("organ."):
                    yield rel, name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "organ":
                for alias in node.names:
                    if alias.name == "graph" or alias.name.startswith("graph."):
                        continue
                    yield rel, "organ." + alias.name, node.lineno
            elif module.startswith("organ."):
                yield rel, module, node.lineno


def _violations():
    found = Counter()
    locations = {}
    for path, rel in _serving_files():
        for rel, module, line in _organ_imports(path, rel):
            if module == "organ.graph" or module.startswith("organ.graph."):
                continue
            found[(rel, module)] += 1
            locations.setdefault((rel, module), line)
    return found, locations


def test_no_new_organ_imports_outside_loop():
    found, locations = _violations()
    new = found - KNOWN
    removed = KNOWN - found
    details = []
    if new:
        details.append("new organ imports outside loop_moves:")
        details.extend(
            f"  {rel}:{locations[(rel, module)]}: {module} ({count})"
            for (rel, module), count in sorted(new.items())
        )
    if removed:
        details.append("known violations removed; shrink KNOWN:")
        details.extend(
            f"  {rel}: {module} ({count})"
            for (rel, module), count in sorted(removed.items())
        )
    assert not new and not removed, "\n".join(details)
