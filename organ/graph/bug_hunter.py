# Proven in proofs/RebarWriter.lean
"""Stack trace parser and call-graph suspect localizer committing to TurnGraph."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from organ.graph.code_engram import CodeEngram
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
}


@dataclass(frozen=True)
class StackFrame:
    """One parsed stack frame from a runtime traceback or panic."""

    language: str
    file: str
    lineno: int
    symbol: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_int(text: str) -> int | None:
    s = text.strip()
    if s.isdigit():
        return int(s)
    return None


def _infer_lang(filepath: str) -> str:
    return _EXT_TO_LANG.get(Path(filepath).suffix.lower(), "unknown")


def _split_file_line_col(loc: str) -> tuple[str, int] | None:
    """Split ``path/to/file.ext:42`` or ``path/to/file.ext:42:9`` from the right."""
    text = loc.strip()
    if not text or ":" not in text:
        return None
    parts = text.rsplit(":", 2)
    if len(parts) == 3:
        maybe_line = _parse_int(parts[1])
        maybe_col = _parse_int(parts[2])
        if maybe_line is not None and maybe_col is not None and parts[0]:
            return parts[0].strip(), maybe_line
    parts2 = text.rsplit(":", 1)
    if len(parts2) == 2:
        maybe_line = _parse_int(parts2[1])
        if maybe_line is not None and parts2[0]:
            return parts2[0].strip(), maybe_line
    return None


def _parse_python_frame(stripped: str) -> StackFrame | None:
    """Parse ``File "foo.py", line 42, in bar``."""
    if not stripped.startswith('File "'):
        return None
    rest = stripped[len('File "') :]
    q_end = rest.find('"')
    if q_end == -1:
        return None
    filepath = rest[:q_end]
    after = rest[q_end + 1 :].strip()
    if not after.startswith(", line "):
        return None
    after_line = after[len(", line ") :]
    comma = after_line.find(",")
    if comma == -1:
        lineno = _parse_int(after_line)
        symbol = ""
    else:
        lineno = _parse_int(after_line[:comma])
        tail = after_line[comma + 1 :].strip()
        if tail.startswith("in "):
            symbol = tail[3:].strip()
        else:
            symbol = ""
    if lineno is None or not filepath:
        return None
    return StackFrame(language="python", file=filepath, lineno=lineno, symbol=symbol)


def _extract_rust_prev_symbol(prev_line: str) -> str:
    """Extract symbol from a preceding Rust backtrace line like ``0: crate::foo::bar``."""
    s = prev_line.strip()
    colon = s.find(":")
    if colon == -1:
        return ""
    prefix = s[:colon].strip()
    if not prefix.isdigit():
        return ""
    return s[colon + 1 :].strip()


def _parse_at_frame(stripped: str, prev_line: str) -> StackFrame | None:
    """Parse Rust ``at src/lib.rs:42:9`` or JS/TS ``at fnName (file.ts:10:5)``."""
    line = stripped
    if not line.startswith("at "):
        colon = line.find(":")
        if colon != -1 and line[:colon].strip().isdigit():
            after_idx = line[colon + 1 :].strip()
            if after_idx.startswith("at "):
                line = after_idx
    if not line.startswith("at "):
        return None
    body = line[3:].strip()
    if not body:
        return None

    # JS/TS form: ``fnName (file.ts:10:5)``
    if body.endswith(")") and "(" in body:
        lparen = body.rfind("(")
        sym = body[:lparen].strip()
        if sym.startswith("async "):
            sym = sym[6:].strip()
        loc = body[lparen + 1 : -1].strip()
        parsed = _split_file_line_col(loc)
        if parsed is None:
            return None
        filepath, lineno = parsed
        lang = _infer_lang(filepath)
        if lang == "unknown":
            lang = "javascript"
        return StackFrame(language=lang, file=filepath, lineno=lineno, symbol=sym)

    # Rust or anonymous JS/TS form: ``at src/lib.rs:42:9`` or ``at file.ts:10:5``
    parsed = _split_file_line_col(body)
    if parsed is None:
        return None
    filepath, lineno = parsed
    lang = _infer_lang(filepath)
    if lang == "rust":
        symbol = _extract_rust_prev_symbol(prev_line)
        return StackFrame(language="rust", file=filepath, lineno=lineno, symbol=symbol)
    if lang in ("javascript", "typescript"):
        return StackFrame(language=lang, file=filepath, lineno=lineno, symbol="")
    return None


def _parse_go_frame(stripped: str, prev_line: str) -> StackFrame | None:
    """Parse Go panic location line ``file.go:15 +0x39`` paired with ``pkg.Fn(...)``."""
    first_tok = stripped.split()[0] if stripped else ""
    if ".go:" not in first_tok:
        return None
    parsed = _split_file_line_col(first_tok)
    if parsed is None:
        return None
    filepath, lineno = parsed
    if not filepath.endswith(".go"):
        return None
    prev = prev_line.strip()
    symbol = ""
    if "(" in prev:
        symbol = prev[: prev.find("(")].strip()
    return StackFrame(language="go", file=filepath, lineno=lineno, symbol=symbol)


def parse_stack_trace(trace_text: str) -> list[StackFrame]:
    """Parse Python, Rust, JS/TS, and Go stack traces into ``StackFrame`` records."""
    frames: list[StackFrame] = []
    prev_non_empty = ""
    for raw_line in trace_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        frame = (
            _parse_python_frame(stripped)
            or _parse_at_frame(stripped, prev_non_empty)
            or _parse_go_frame(stripped, prev_non_empty)
        )
        if frame is not None:
            frames.append(frame)
        prev_non_empty = stripped
    return frames


def _short_symbol(symbol: str) -> str:
    """Extract the leaf identifier from a qualified symbol name."""
    s = symbol.strip()
    if not s:
        return ""
    if "::" in s:
        s = s.rsplit("::", 1)[-1]
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    return s.strip()


def _engram_lookup(engram: CodeEngram, symbol: str) -> tuple[bool, str, int, str]:
    """Return ``(in_engram, file, lineno, language)`` for ``symbol`` if indexed."""
    eids = sorted(engram._name_to_entry_ids.get(symbol, ()))
    if not eids:
        return False, "", 0, ""
    entry = engram.entries.get(eids[0])
    if entry is None:
        return False, "", 0, ""
    return True, entry.file, entry.lineno, entry.language


def localize_suspects(
    trace_text: str,
    engram: CodeEngram,
    graph: TurnGraph,
    *,
    hops: int = 1,
    for_: str = "",
    move: str = "bug_hunter",
) -> list[dict[str, Any]]:
    """Localize suspect functions from ``trace_text`` and ``engram``, committing to ``TurnGraph``.

    Direct crash frames rank highest, followed by outer stack frames, then
    ``hops``-hop callees and callers from ``engram.call_graph_neighbors``.
    """
    frames = parse_stack_trace(trace_text)
    if not frames:
        return []

    candidates: dict[str, dict[str, Any]] = {}

    def _upsert(
        symbol: str,
        *,
        score: float,
        relation: str,
        hop: int,
        file: str,
        lineno: int,
        language: str,
        via: str,
    ) -> None:
        if not symbol:
            return
        in_engram, e_file, e_line, e_lang = _engram_lookup(engram, symbol)
        existing = candidates.get(symbol)
        if existing is not None and existing["score"] >= score:
            return
        candidates[symbol] = {
            "symbol": symbol,
            "score": round(score, 4),
            "relation": relation,
            "hop": hop,
            "file": file or e_file,
            "lineno": lineno or e_line,
            "language": language or e_lang,
            "via": via,
            "in_engram": in_engram,
        }

    total = len(frames)
    for idx, frame in enumerate(frames):
        # Python tracebacks list outermost -> innermost; Rust/JS/TS/Go list innermost -> outermost.
        frame_dist = (total - 1 - idx) if frame.language == "python" else idx
        is_crash = frame_dist == 0
        base_score = 1.0 if is_crash else max(0.6, 0.9 - 0.05 * frame_dist)
        relation = "crash_frame" if is_crash else "stack_frame"

        raw_sym = frame.symbol.strip()
        short_sym = _short_symbol(raw_sym)
        canonical = short_sym if (short_sym and short_sym in engram._name_to_entry_ids) else (raw_sym or short_sym)

        if canonical:
            _upsert(
                canonical,
                score=base_score,
                relation=relation,
                hop=0,
                file=frame.file,
                lineno=frame.lineno,
                language=frame.language,
                via=canonical,
            )

        lookup_syms: list[str] = []
        for s in (canonical, raw_sym, short_sym):
            if s and s not in lookup_syms:
                lookup_syms.append(s)

        for sym in lookup_syms:
            neighbors = engram.call_graph_neighbors(sym, hops=hops)
            for callee in neighbors.get("calls", []):
                _upsert(
                    callee,
                    score=0.5 / (1.0 + 0.1 * frame_dist),
                    relation="callee",
                    hop=1,
                    file="",
                    lineno=0,
                    language=frame.language,
                    via=sym,
                )
            for caller in neighbors.get("called_by", []):
                _upsert(
                    caller,
                    score=0.45 / (1.0 + 0.1 * frame_dist),
                    relation="caller",
                    hop=1,
                    file="",
                    lineno=0,
                    language=frame.language,
                    via=sym,
                )

    ranked = sorted(
        candidates.values(),
        key=lambda item: (-item["score"], item["hop"], item["symbol"]),
    )

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        payload = {
            "type": "suspect_function",
            "symbol": item["symbol"],
            "rank": rank,
            "score": item["score"],
            "relation": item["relation"],
            "hop": item["hop"],
            "file": item["file"],
            "lineno": item["lineno"],
            "language": item["language"],
            "via": item["via"],
            "in_engram": item["in_engram"],
        }
        node_id = graph.add(
            "evidence",
            payload,
            move=move,
            for_=for_,
            reason=f"bug_hunter:{item['relation']}:{item['symbol']}",
        )
        results.append({**item, "rank": rank, "node_id": node_id})

    return results
