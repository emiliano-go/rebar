"""Static census of broad except handlers in the decision-path packages.

Scope: organ/, core_py/, model/, tool_system/ (non-test .py files).
For each broad handler (bare, Exception, BaseException, or a tuple holding one)
it reports file:line, whether the handler is silent, and whether the enclosing
function is reachable from the API layer.

Silent: the handler body has no `raise` and no call. `pass`, `return None`,
`x = None` and `continue` are silent; anything that logs, counts or calls a
fallback is not.

On API path: name-based static reachability. Roots are every function defined in
tool_system/api_*.py. Edges are calls whose callee name matches any function
defined in scope. Name matching over-approximates (a common name such as `get`
links every definition named `get`). Two numbers are reported: `on_api_path`
ignores callee names defined in more than FANOUT_LIMIT functions (a pruned
estimate that can miss real paths); `api_path_upper` follows every name (an
upper bound). The true count lies between them.

Usage: python scripts/measure/except_census.py [--root DIR] [--json] [--list]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

SCOPE_DIRS = ("organ", "core_py", "model", "tool_system")
API_ROOT_GLOB = "tool_system/api_*.py"
BROAD_NAMES = frozenset({"Exception", "BaseException"})
FANOUT_LIMIT = 3


@dataclass
class Site:
    path: str
    line: int
    end_line: int
    handler: str
    broad_kind: str
    silent: bool
    enclosing: str
    on_api_path: bool
    api_path_upper: bool


def is_test_file(path: Path) -> bool:
    name = path.name
    return name.endswith("_test.py") or name.startswith("test_") or "tests" in path.parts


def scope_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for d in SCOPE_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts or "fixtures" in p.parts:
                continue
            if is_test_file(p.relative_to(root)):
                continue
            files.append(p)
    return files


def broad_kind(type_node: ast.expr | None) -> str | None:
    """Return the broad kind of an except clause, or None if it is narrow."""
    if type_node is None:
        return "bare"
    names: list[ast.expr] = list(type_node.elts) if isinstance(type_node, ast.Tuple) \
        else [type_node]
    for node in names:
        if isinstance(node, ast.Name) and node.id in BROAD_NAMES:
            return node.id
        if isinstance(node, ast.Attribute) and node.attr in BROAD_NAMES:
            return node.attr
    return None


def is_silent(body: list[ast.stmt]) -> bool:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Raise, ast.Call)):
                return False
    return True


def _callee_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class _Index(ast.NodeVisitor):
    """Collects functions (with qualname and call names) and broad except sites."""

    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.stack: list[str] = []
        self.functions: list[tuple[str, str, set[str]]] = []  # (qualname, name, calls)
        self.fn_stack: list[set[str]] = []
        self.sites: list[tuple[int, int, str, str, bool, str]] = []

    def _enter_fn(self, node: ast.AST, name: str) -> None:
        self.stack.append(name)
        qual = ".".join(self.stack)
        calls: set[str] = set()
        self.functions.append((qual, name, calls))
        self.fn_stack.append(calls)
        self.generic_visit(node)
        self.fn_stack.pop()
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._enter_fn(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._enter_fn(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = _callee_name(node)
        if name and self.fn_stack:
            self.fn_stack[-1].add(name)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:  # noqa: N802
        kind = broad_kind(node.type)
        if kind is not None:
            handler = "bare" if node.type is None else ast.unparse(node.type)
            enclosing = ".".join(self.stack) or "<module>"
            end = max((getattr(s, "end_lineno", s.lineno) or s.lineno) for s in node.body)
            self.sites.append((node.lineno, end, handler, kind,
                               is_silent(node.body), enclosing))
        self.generic_visit(node)


def _parse(root: Path, path: Path) -> _Index | None:
    """Return the index of one file, or None if it is not valid Python 3."""
    rel = path.relative_to(root).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return None
    idx = _Index(rel)
    idx.visit(tree)
    return idx


def api_reachable(indexes: dict[str, _Index],
                  fanout_limit: int | None) -> set[tuple[str, str]]:
    """Return (rel path, qualname) of functions reachable from the API layer by name.

    Callee names defined in more than `fanout_limit` functions are not followed;
    None follows every name.
    """
    by_name: dict[str, list[tuple[str, str]]] = {}
    calls_of: dict[tuple[str, str], set[str]] = {}
    for rel, idx in indexes.items():
        for qual, name, calls in idx.functions:
            key = (rel, qual)
            by_name.setdefault(name, []).append(key)
            calls_of[key] = calls
    queue: deque[tuple[str, str]] = deque(
        key for key in calls_of if _is_api_root(key[0]))
    seen: set[tuple[str, str]] = set(queue)
    while queue:
        key = queue.popleft()
        for callee in calls_of[key]:
            targets = by_name.get(callee, [])
            if fanout_limit is not None and len(targets) > fanout_limit:
                continue
            for nxt in targets:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    return seen


def _is_api_root(rel: str) -> bool:
    return Path(rel).match(API_ROOT_GLOB)


def collect_sites(root: Path, unparsed: list[str] | None = None) -> list[Site]:
    root = root.resolve()
    indexes: dict[str, _Index] = {}
    for path in scope_files(root):
        idx = _parse(root, path)
        rel = path.relative_to(root).as_posix()
        if idx is None:
            if unparsed is not None:
                unparsed.append(rel)
            continue
        indexes[rel] = idx
    pruned = api_reachable(indexes, FANOUT_LIMIT)
    upper = api_reachable(indexes, None)
    out: list[Site] = []
    for rel in sorted(indexes):
        for line, end, handler, kind, silent, enclosing in indexes[rel].sites:
            key = (rel, enclosing)
            named = enclosing != "<module>"
            out.append(Site(rel, line, end, handler, kind, silent, enclosing,
                            named and key in pruned, named and key in upper))
    return out


def summarize(sites: list[Site]) -> dict:
    per_dir: dict[str, dict[str, int]] = {}
    for s in sites:
        top = s.path.split("/", 1)[0]
        row = per_dir.setdefault(top, {"broad": 0, "silent": 0, "on_api_path": 0})
        row["broad"] += 1
        row["silent"] += int(s.silent)
        row["on_api_path"] += int(s.on_api_path)
    return {
        "broad_total": len(sites),
        "silent_total": sum(s.silent for s in sites),
        "on_api_path_total": sum(s.on_api_path for s in sites),
        "api_path_upper_total": sum(s.api_path_upper for s in sites),
        "silent_on_api_path": sum(s.silent and s.on_api_path for s in sites),
        "silent_api_path_upper": sum(s.silent and s.api_path_upper for s in sites),
        "by_dir": dict(sorted(per_dir.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument("--list", action="store_true", help="print every site")
    args = parser.parse_args(argv)
    unparsed: list[str] = []
    sites = collect_sites(Path(args.root), unparsed)
    summary = summarize(sites)
    summary["unparsed_files"] = unparsed
    if args.json:
        json.dump({"summary": summary, "sites": [asdict(s) for s in sites]},
                  sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    print("broad excepts in %s: %d" % (", ".join(SCOPE_DIRS), summary["broad_total"]))
    print("  silent: %d" % summary["silent_total"])
    print("  on API path: %d (pruned, lower) .. %d (unpruned, upper)" % (
        summary["on_api_path_total"], summary["api_path_upper_total"]))
    print("  silent AND on API path: %d (lower) .. %d (upper)" % (
        summary["silent_on_api_path"], summary["silent_api_path_upper"]))
    if unparsed:
        print("  unparsed (skipped): %s" % ", ".join(unparsed))
    for top, row in summary["by_dir"].items():
        print("  %-12s broad=%-4d silent=%-4d on_api_path=%d" % (
            top + "/", row["broad"], row["silent"], row["on_api_path"]))
    if args.list:
        for s in sites:
            flags = ("silent " if s.silent else "") + (
                "api-path" if s.on_api_path else "api-path?" if s.api_path_upper else "")
            print("%s:%d %s [%s] in %s %s" % (s.path, s.line, s.handler, s.broad_kind,
                                             s.enclosing, flags.strip()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
