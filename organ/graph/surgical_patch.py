# Proven in proofs/RebarFileEdit.lean and proofs/RebarWriter.lean
"""Surgical function-level patching with pre-write lint gating and exact rollback.

Aligned with:
- `proofs/RebarFileEdit.lean` (`splice`, `take_splice`, `drop_splice`, `undo_restores`):
  only the located symbol span is replaced, and `PatchReceipt.rollback()` restores
  the exact `original_text`.
- `proofs/RebarWriter.lean`: every applied or rejected patch is committed to
  `TurnGraph` as an `evidence` (`subtype="surgical_patch_applied"`) or `miss`
  (`subtype="surgical_patch_rejected"`) node.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import tempfile
from dataclasses import dataclass

from organ.graph.code_lang import DEFAULT_LANGUAGE_REGISTRY
from organ.graph.code_lint_gate import lint_code
from organ.graph.turn_graph import TurnGraph


def _atomic_write_text(file_path: pathlib.Path, content: str) -> None:
    """Write `content` to `file_path` atomically via temp file + `os.replace`."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.",
        suffix=".tmp",
        dir=str(file_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, file_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class PatchReceipt:
    """Receipt for a surgical patch, supporting exact rollback (`undo_restores`)."""

    file_path: pathlib.Path
    symbol_name: str
    original_text: str
    patched_text: str
    lineno_start: int
    lineno_end: int
    node_id: str

    def rollback(self) -> None:
        """Restore exact `original_text` to `file_path` atomically."""
        _atomic_write_text(pathlib.Path(self.file_path), self.original_text)


def _locate_python_symbol(source: str, symbol_name: str, filename: str = "<string>") -> tuple[int, int] | None:
    """Locate 1-indexed inclusive `(lineno_start, lineno_end)` of a Python symbol via AST."""
    tree = ast.parse(source, filename=filename)
    target_parts = symbol_name.split(".")

    def _span(node: ast.AST) -> tuple[int, int] | None:
        end_lineno = getattr(node, "end_lineno", None)
        lineno = getattr(node, "lineno", None)
        if lineno is None or end_lineno is None:
            return None
        decorators = getattr(node, "decorator_list", None) or []
        start = min((d.lineno for d in decorators), default=lineno)
        return start, end_lineno

    if len(target_parts) == 2:
        cls_name, method_name = target_parts
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method_name:
                        return _span(child)
        return None

    # Prefer top-level match first, then any nested function/class match.
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol_name:
            return _span(node)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol_name:
            return _span(node)
    return None


def _build_decl_patterns(symbol_name: str, language: str) -> list[re.Pattern[str]]:
    esc = re.escape(symbol_name)
    patterns: list[str] = []
    if language == "rust":
        patterns.append(
            rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
            rf"(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+{esc}\b"
        )
    elif language == "go":
        patterns.append(rf"^\s*func\s+(?:\([^)]*\)\s+)?{esc}\b")
    elif language in ("javascript", "typescript"):
        patterns.append(rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*{esc}\b")
        patterns.append(
            rf"^\s*(?:export\s+)?(?:const|let|var)\s+{esc}\s*=\s*(?:async\s+)?"
            rf"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"
        )
        patterns.append(
            rf"^\s*(?:(?:public|private|protected|static|async|readonly|override)\s+)*{esc}\s*\([^)]*\)\s*(?::[^{{]+)?\{{"
        )
    elif language in ("c", "cpp"):
        patterns.append(
            rf"^\s*(?:[\w:\*&\s<>~]+?)\b{esc}\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:\{{|$)"
        )
    else:
        patterns.append(
            rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|func|function|def)\s+{esc}\b"
        )
    return [re.compile(p) for p in patterns]


def _scan_brace_span(lines: list[str], start_idx: int) -> tuple[int, int] | None:
    """Given 0-indexed `start_idx`, find 1-indexed inclusive span matching `{` ... `}`."""
    depth = 0
    seen_open = False
    in_block_comment = False

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        i = 0
        n = len(line)
        in_str: str | None = None
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""

            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue

            if in_str is not None:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue

            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ('"', "'", "`"):
                in_str = ch
                i += 1
                continue

            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth == 0:
                    return start_idx + 1, idx + 1
            i += 1

    return None


def _scan_indent_span(lines: list[str], start_idx: int) -> tuple[int, int]:
    """Fallback indentation-based span detection (1-indexed inclusive)."""
    base_line = lines[start_idx]
    base_indent = len(base_line) - len(base_line.lstrip(" \t"))
    end_idx = start_idx
    for idx in range(start_idx + 1, len(lines)):
        stripped = lines[idx].strip()
        if not stripped:
            continue
        indent = len(lines[idx]) - len(lines[idx].lstrip(" \t"))
        if indent <= base_indent:
            break
        end_idx = idx
    return start_idx + 1, end_idx + 1


def _locate_non_python_symbol(source: str, symbol_name: str, language: str) -> tuple[int, int] | None:
    """Locate 1-indexed inclusive `(lineno_start, lineno_end)` for brace/indent languages."""
    lines = source.splitlines()
    patterns = _build_decl_patterns(symbol_name, language)
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if any(pat.search(line) for pat in patterns):
            start_idx = idx
            break
    if start_idx is None:
        return None

    brace_span = _scan_brace_span(lines, start_idx)
    if brace_span is not None:
        return brace_span
    return _scan_indent_span(lines, start_idx)


def _splice_lines(original_text: str, lineno_start: int, lineno_end: int, new_body: str) -> str:
    """Replace 1-indexed inclusive line range `[lineno_start, lineno_end]` with `new_body`."""
    lines = original_text.splitlines(keepends=True)
    before = lines[: lineno_start - 1]
    replaced = lines[lineno_start - 1 : lineno_end]
    after = lines[lineno_end:]

    new_lines = new_body.splitlines(keepends=True)
    needs_newline = bool(after) or (bool(replaced) and replaced[-1].endswith("\n"))
    if new_lines and needs_newline and not new_lines[-1].endswith("\n"):
        new_lines[-1] = new_lines[-1] + "\n"
    elif not new_lines and needs_newline:
        new_lines = ["\n"]

    return "".join(before + new_lines + after)


def apply_surgical_function_patch(
    file_path: pathlib.Path,
    symbol_name: str,
    new_body: str,
    graph: TurnGraph,
    *,
    language: str = "",
    for_: str = "",
    move: str = "surgical_patch",
) -> tuple[bool, PatchReceipt | None, str]:
    """Surgically replace `symbol_name` in `file_path`, lint before write, and commit to `graph`."""
    path = pathlib.Path(file_path)
    if not path.exists():
        reason = f"file_not_found: {path}"
        graph.add(
            "miss",
            {
                "subtype": "surgical_patch_rejected",
                "file_path": str(path),
                "symbol_name": symbol_name,
                "reason": reason,
            },
            move=move,
            for_=for_,
        )
        return False, None, reason

    original_text = path.read_text(encoding="utf-8")
    spec = DEFAULT_LANGUAGE_REGISTRY.detect(filename=str(path), language=language)
    lang_name = spec.name

    try:
        if lang_name == "python":
            span = _locate_python_symbol(original_text, symbol_name, filename=str(path))
        else:
            span = _locate_non_python_symbol(original_text, symbol_name, language=lang_name)
    except SyntaxError as exc:
        reason = f"source_syntax_error: {exc}"
        graph.add(
            "miss",
            {
                "subtype": "surgical_patch_rejected",
                "file_path": str(path),
                "symbol_name": symbol_name,
                "language": lang_name,
                "reason": reason,
            },
            move=move,
            for_=for_,
        )
        return False, None, reason

    if span is None:
        reason = f"symbol_not_found: {symbol_name}"
        graph.add(
            "miss",
            {
                "subtype": "surgical_patch_rejected",
                "file_path": str(path),
                "symbol_name": symbol_name,
                "language": lang_name,
                "reason": reason,
            },
            move=move,
            for_=for_,
        )
        return False, None, reason

    lineno_start, lineno_end = span
    patched_text = _splice_lines(original_text, lineno_start, lineno_end, new_body)

    lint_ok, _lint_ids, diagnostics = lint_code(
        patched_text,
        graph,
        language=lang_name,
        filename=str(path),
        for_=for_,
        move=move,
    )
    if not lint_ok:
        reason = f"lint_failed: {diagnostics[0].get('error', 'syntax_error') if diagnostics else 'lint_error'}"
        graph.add(
            "miss",
            {
                "subtype": "surgical_patch_rejected",
                "file_path": str(path),
                "symbol_name": symbol_name,
                "language": lang_name,
                "lineno_start": lineno_start,
                "lineno_end": lineno_end,
                "reason": reason,
                "diagnostics": diagnostics,
            },
            move=move,
            for_=for_,
        )
        return False, None, reason

    _atomic_write_text(path, patched_text)
    node_id = graph.add(
        "evidence",
        {
            "subtype": "surgical_patch_applied",
            "status": "done",
            "file_path": str(path),
            "symbol_name": symbol_name,
            "language": lang_name,
            "lineno_start": lineno_start,
            "lineno_end": lineno_end,
        },
        move=move,
        for_=for_,
    )
    receipt = PatchReceipt(
        file_path=path,
        symbol_name=symbol_name,
        original_text=original_text,
        patched_text=patched_text,
        lineno_start=lineno_start,
        lineno_end=lineno_end,
        node_id=node_id,
    )
    return True, receipt, "surgical_patch_applied"
