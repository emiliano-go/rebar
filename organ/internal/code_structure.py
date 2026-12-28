"""F2 code structure: symbols and imports of Python files, read with the `ast` module.

Operates inside the same declared root as F1 (see files.py). A path may name one .py file or a
directory, which is walked for .py files without following symlinks. Each file is reported with
its sha256. Files that cannot be read or parsed are listed in `skipped` with a reason.

Symbols: classes, functions and async functions at module and class level (qualified as
'Class.method'), and simple name assignments at module and class level. Definitions nested in
function bodies are not symbols. Imports: every Import and ImportFrom in the file, including
ones inside functions. References are not extracted.
"""

from __future__ import annotations

import ast
import os
from typing import Any

from organ.graph.executor import Operation, OrganResult
from organ.internal.files import (Entry, FileRefusal, FileRoot, DEFAULT_MAX_FILE_BYTES,
                                  guarded, sha256_hex)

PRODUCER = "organ.internal.code_structure"
OPERATION = "F2_code_structure"
DEFAULT_MAX_FILES = 200
MAX_FILES = 500
INCLUDE = ("symbols", "imports", "both")

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string",
                 "description": "A .py file or a directory, relative to the declared root."},
        "include": {"type": "string", "enum": list(INCLUDE)},
        "max_files": {"type": "integer", "description": "1 to 500 files in one call."},
    },
    "required": ["path"],
    "additionalProperties": False,
}


def _symbols(body: list[ast.stmt], prefix: str, out: list[dict[str, Any]]) -> None:
    """Collect definitions from one class or module body. Function bodies are not entered."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            name = prefix + node.name
            out.append({"name": name, "kind": "class", "line": node.lineno,
                        "end_line": node.end_lineno})
            _symbols(node.body, name + ".", out)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            out.append({"name": prefix + node.name, "kind": kind, "line": node.lineno,
                        "end_line": node.end_lineno})
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    out.append({"name": prefix + target.id, "kind": "variable",
                                "line": node.lineno, "end_line": node.end_lineno})


def _imports(tree: ast.Module) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append({"module": alias.name, "name": "", "alias": alias.asname or "",
                            "level": 0, "line": node.lineno})
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                out.append({"module": node.module or "", "name": alias.name,
                            "alias": alias.asname or "", "level": node.level,
                            "line": node.lineno})
    out.sort(key=lambda item: (item["line"], item["module"], item["name"], item["alias"]))
    return out


def analyze(root: FileRoot, entry: Entry, include: str) -> dict[str, Any]:
    """Read and parse one Python file. Raises FileRefusal for unreadable or unparsable input."""
    if entry.real is None:
        raise FileRefusal("failed", "not_regular_file")
    data = root.read_bytes(entry.real)
    try:
        tree = ast.parse(data, filename=entry.rel)
    except SyntaxError:
        raise FileRefusal("failed", "syntax_error") from None
    except RecursionError:
        raise FileRefusal("failed", "too_deep") from None
    record: dict[str, Any] = {"path": entry.rel, "sha256": sha256_hex(data)}
    if include in ("symbols", "both"):
        symbols: list[dict[str, Any]] = []
        _symbols(tree.body, "", symbols)
        record["symbols"] = symbols
    if include in ("imports", "both"):
        record["imports"] = _imports(tree)
    return record


def _run(root: FileRoot, args: dict[str, Any]) -> OrganResult:
    start = root.resolve(args["path"])
    include = args.get("include", "both")
    max_files = args.get("max_files", DEFAULT_MAX_FILES)
    if not 1 <= max_files <= MAX_FILES:
        raise FileRefusal("failed", "invalid_max_files")
    if start.is_file():
        if not start.name.endswith(".py"):
            raise FileRefusal("failed", "not_python")
        record = analyze(root, Entry(root.relative(start), "file", None, start), include)
        value = {"path": root.relative(start), "files": [record], "skipped": [],
                 "truncated": False}
    elif start.is_dir():
        files: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        truncated = False
        for entry in root.scan(start, True):
            if not entry.rel.endswith(".py"):
                continue
            if entry.kind != "file":
                skipped.append({"path": entry.rel, "reason": entry.kind})
                continue
            if len(files) >= max_files:
                truncated = True
                break
            try:
                files.append(analyze(root, entry, include))
            except FileRefusal as refusal:
                skipped.append({"path": entry.rel, "reason": refusal.reason})
        value = {"path": root.relative(start), "files": files, "skipped": skipped,
                 "truncated": truncated}
    else:
        raise FileRefusal("missing", "not_found")
    return OrganResult(status="done", value=value,
                       evidence=(("record", value, {"operation": OPERATION}),))


def code_structure_operations(root: str | os.PathLike[str],
                              max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
                              ) -> tuple[Operation, ...]:
    """Return the F2 operation bound to `root`. Read-only; files are never executed."""
    declared = FileRoot(root, max_file_bytes)
    return (Operation(name=OPERATION, parameters=PARAMETERS, access="read",
                      invoke=guarded(PARAMETERS, lambda a: _run(declared, a)),
                      producer=PRODUCER),)
