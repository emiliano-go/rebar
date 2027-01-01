# Proven in proofs/RebarWriter.lean
"""Structured multi-language compiler/typechecker diagnostics feeding TurnGraph and exec_reloop."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from organ.graph.turn_graph import TurnGraph

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".rs": "rust",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
}

_DEFAULT_TOOL: dict[str, str] = {
    "python": "mypy",
    "rust": "rustc",
    "typescript": "tsc",
    "javascript": "tsc",
    "go": "go",
    "c": "gcc",
    "cpp": "g++",
}


@dataclass(frozen=True)
class CompilerDiagnostic:
    language: str
    tool: str
    file: str
    lineno: int
    col: int
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_language(filepath: str, explicit: str) -> str:
    if explicit and explicit != "auto":
        return explicit
    suffix = Path(filepath).suffix.lower()
    return _EXT_TO_LANG.get(suffix, "unknown")


def _is_rule_code(token: str) -> bool:
    """True for compact lint/compiler codes like F401, E501, UP007, TS2322, E0308."""
    if len(token) < 3 or len(token) > 10:
        return False
    i = 0
    while i < len(token) and token[i].isupper() and token[i].isascii():
        i += 1
    if i == 0 or i == len(token):
        return False
    return token[i:].isdigit()


def _parse_int(text: str) -> int | None:
    s = text.strip()
    if s.isdigit():
        return int(s)
    return None


def _extract_trailing_code(message: str) -> tuple[str, str]:
    """Extract trailing bracketed code like `[assignment]` or `[-Wunused]` if present."""
    msg = message.strip()
    if msg.endswith("]") and "[" in msg:
        idx = msg.rfind("[")
        candidate = msg[idx + 1 : -1].strip()
        if candidate and " " not in candidate:
            return candidate, msg[:idx].strip()
    if msg.endswith(")") and "(" in msg:
        idx = msg.rfind("(")
        candidate = msg[idx + 1 : -1].strip()
        if candidate.startswith("report") and " " not in candidate:
            return candidate, msg[:idx].strip()
    return "", msg


def _parse_tsc_line(line: str, language: str, tool: str) -> CompilerDiagnostic | None:
    """Parse TypeScript `src/app.ts(10,5): error TS2322: message`."""
    sep = line.find("): ")
    if sep == -1:
        return None
    left = line[:sep]
    right = line[sep + 3 :].strip()
    lparen = left.rfind("(")
    if lparen == -1:
        return None
    filepath = left[:lparen].strip()
    coords = left[lparen + 1 :].split(",")
    if not filepath or len(coords) != 2:
        return None
    lineno = _parse_int(coords[0])
    col = _parse_int(coords[1])
    if lineno is None or col is None:
        return None

    colon = right.find(":")
    if colon == -1:
        return None
    head_tokens = right[:colon].strip().split()
    message = right[colon + 1 :].strip()
    if not head_tokens:
        return None
    severity = head_tokens[0].lower()
    if severity not in ("error", "warning", "info", "note"):
        return None
    code = head_tokens[1] if len(head_tokens) >= 2 else ""
    lang = _infer_language(filepath, language)
    if lang == "unknown":
        lang = "typescript"
    return CompilerDiagnostic(
        language=lang,
        tool=tool or "tsc",
        file=filepath,
        lineno=lineno,
        col=col,
        code=code,
        message=message,
        severity=severity,
    )


def _parse_rust_header(line: str) -> tuple[str, str, str] | None:
    """Parse rustc header `error[E0308]: message` or `warning: message`."""
    stripped = line.lstrip()
    for sev in ("error", "warning"):
        if stripped.startswith(sev + "["):
            close = stripped.find("]:")
            if close != -1:
                code = stripped[len(sev) + 1 : close].strip()
                msg = stripped[close + 2 :].strip()
                return sev, code, msg
        elif stripped.startswith(sev + ":"):
            msg = stripped[len(sev) + 1 :].strip()
            return sev, "", msg
    return None


def _parse_rust_location(line: str) -> tuple[str, int, int] | None:
    """Parse rustc location `--> src/lib.rs:42:9`."""
    stripped = line.lstrip()
    if not stripped.startswith("--> "):
        return None
    loc = stripped[4:].strip()
    parts = loc.rsplit(":", 2)
    if len(parts) == 3:
        lineno = _parse_int(parts[1])
        col = _parse_int(parts[2])
        if lineno is not None and col is not None and parts[0]:
            return parts[0], lineno, col
    if len(parts) >= 2:
        parts2 = loc.rsplit(":", 1)
        lineno = _parse_int(parts2[1])
        if lineno is not None and parts2[0]:
            return parts2[0], lineno, 0
    return None


def _parse_colon_line(line: str, language: str, tool: str) -> CompilerDiagnostic | None:
    """Parse `file:line:col: rest` or `file:line:col - rest` (Python, Go, C/C++)."""
    # Handle pyright `file.py:12:5 - error: msg` format
    pyright_sep = line.find(" - ")
    loc_part = line
    rest = ""
    is_pyright = False
    if pyright_sep != -1:
        candidate_loc = line[:pyright_sep]
        candidate_rest = line[pyright_sep + 3 :].strip()
        if candidate_rest.startswith(("error:", "warning:", "information:")):
            loc_part = candidate_loc
            rest = candidate_rest
            is_pyright = True

    if is_pyright:
        parts = loc_part.rsplit(":", 2)
        if len(parts) != 3:
            return None
        filepath, line_s, col_s = parts[0].strip(), parts[1], parts[2]
        lineno = _parse_int(line_s)
        col = _parse_int(col_s)
        if not filepath or lineno is None or col is None:
            return None
    else:
        parts = line.split(":")
        if len(parts) < 3:
            return None
        filepath = parts[0].strip()
        if not filepath or " " in filepath:
            return None
        lineno = _parse_int(parts[1])
        if lineno is None:
            return None
        col = _parse_int(parts[2])
        if col is not None and len(parts) >= 4:
            rest = ":".join(parts[3:]).strip()
        else:
            col = 0
            rest = ":".join(parts[2:]).strip()

    if not rest:
        return None

    severity = "error"
    code = ""
    message = rest

    if rest.startswith("fatal error:"):
        severity = "error"
        message = rest[len("fatal error:") :].strip()
    elif rest.startswith("error:"):
        severity = "error"
        message = rest[len("error:") :].strip()
    elif rest.startswith("warning:"):
        severity = "warning"
        message = rest[len("warning:") :].strip()
    elif rest.startswith("note:"):
        severity = "note"
        message = rest[len("note:") :].strip()
    elif rest.startswith("information:"):
        severity = "note"
        message = rest[len("information:") :].strip()
    else:
        first_space = rest.find(" ")
        if first_space != -1:
            first_tok = rest[:first_space].strip()
            if _is_rule_code(first_tok):
                code = first_tok
                message = rest[first_space + 1 :].strip()

    if not code:
        extracted_code, stripped_msg = _extract_trailing_code(message)
        if extracted_code:
            code = extracted_code
            message = stripped_msg

    lang = _infer_language(filepath, language)
    inferred_tool = tool
    if not inferred_tool:
        if is_pyright or code.startswith("report"):
            inferred_tool = "pyright"
        elif lang == "python" and _is_rule_code(code):
            inferred_tool = "ruff"
        else:
            inferred_tool = _DEFAULT_TOOL.get(lang, "compiler")

    return CompilerDiagnostic(
        language=lang,
        tool=inferred_tool,
        file=filepath,
        lineno=lineno,
        col=col,
        code=code,
        message=message,
        severity=severity,
    )


def parse_compiler_diagnostics(
    output: str,
    *,
    language: str = "auto",
    tool: str = "",
) -> list[CompilerDiagnostic]:
    """Parse structured diagnostics from compiler/typechecker output using pure token/line parsing."""
    diagnostics: list[CompilerDiagnostic] = []
    pending_rust: tuple[str, str, str] | None = None

    for raw_line in output.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue

        # Rust multi-line diagnostic: `error[E0308]: ...` followed by `--> src/lib.rs:42:9`
        if pending_rust is not None:
            loc = _parse_rust_location(line)
            if loc is not None:
                sev, code, msg = pending_rust
                filepath, lineno, col = loc
                lang = _infer_language(filepath, language)
                if lang == "unknown":
                    lang = "rust"
                diagnostics.append(
                    CompilerDiagnostic(
                        language=lang,
                        tool=tool or "rustc",
                        file=filepath,
                        lineno=lineno,
                        col=col,
                        code=code,
                        message=msg,
                        severity=sev,
                    )
                )
                pending_rust = None
                continue

        rust_hdr = _parse_rust_header(line)
        if rust_hdr is not None:
            pending_rust = rust_hdr
            continue

        tsc_diag = _parse_tsc_line(line, language, tool)
        if tsc_diag is not None:
            diagnostics.append(tsc_diag)
            continue

        colon_diag = _parse_colon_line(line, language, tool)
        if colon_diag is not None:
            diagnostics.append(colon_diag)

    return diagnostics


def commit_diagnostics_to_graph(
    output: str,
    graph: TurnGraph,
    *,
    language: str = "auto",
    tool: str = "",
    for_: str = "",
    move: str = "compiler_diagnostics",
) -> tuple[bool, list[str], list[CompilerDiagnostic]]:
    """Commit parsed compiler diagnostics to TurnGraph as `miss` nodes, or `evidence` if zero errors."""
    diagnostics = parse_compiler_diagnostics(output, language=language, tool=tool)
    errors = [d for d in diagnostics if d.severity == "error"]
    node_ids: list[str] = []

    if errors:
        for diag in diagnostics:
            node_ids.append(
                graph.add(
                    "miss",
                    {**diag.to_dict(), "status": diag.severity},
                    move=move,
                    for_=for_,
                )
            )
        return False, node_ids, diagnostics

    clean_id = graph.add(
        "evidence",
        {
            "status": "done",
            "language": language,
            "tool": tool or "compiler_diagnostics",
            "diagnostics": [d.to_dict() for d in diagnostics],
        },
        move=move,
        for_=for_,
    )
    node_ids.append(clean_id)
    return True, node_ids, diagnostics
