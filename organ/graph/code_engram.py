# Proven in proofs/RebarWriter.lean
"""Auditable Code Engram: language-agnostic codebase/dependency indexer + TurnGraph retriever.

Indexes any project directory, ``.venv``/``site-packages``, ``node_modules``, or
library source tree via ``LanguageRegistry`` into a compact, persistent symbol
engram. Every index build, retrieval query, and long-spec decomposition emits
structured audit records and commits full provenance into ``TurnGraph``.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from organ.graph.code_lang import DEFAULT_LANGUAGE_REGISTRY, LanguageRegistry
from organ.graph.code_organ import _tokenize, extract_8grams
from organ.graph.turn_graph import TurnGraph

import logging

_LOG = logging.getLogger("rebar.code_engram")

_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "target",
        "dist",
        "build",
    }
)

_CALL_EXPR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_NON_CALL_KEYWORDS = frozenset(
    {
        "if",
        "elif",
        "for",
        "while",
        "with",
        "return",
        "yield",
        "def",
        "class",
        "lambda",
        "except",
        "assert",
        "del",
        "raise",
        "switch",
        "catch",
        "match",
        "fn",
        "func",
        "function",
        "sizeof",
        "typeof",
    }
)


def _extract_callees(text: str) -> list[str]:
    """Extract simple ``name(`` call target identifiers, skipping control keywords."""
    out: list[str] = []
    seen: set[str] = set()
    for ident in _CALL_EXPR_RE.findall(text):
        if ident in _NON_CALL_KEYWORDS or ident in seen:
            continue
        seen.add(ident)
        out.append(ident)
    return out


@dataclass(frozen=True)
class EngramEntry:
    """One indexed symbol stored in the Code Engram."""

    entry_id: str
    language: str
    kind: str
    name: str
    signature: str
    docstring: str
    file: str
    lineno: int
    params: tuple[dict[str, Any], ...] = ()
    call_sites: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpecUnit:
    """One decomposed unit from a short prompt or long multi-section spec."""

    unit_id: str
    title: str
    text: str
    tokens: tuple[str, ...]


@dataclass
class AuditEvent:
    """Structured audit/trace event for every CodeEngram operation."""

    event: str
    ts: float
    elapsed_ms: float
    payload: dict[str, Any] = field(default_factory=dict)


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def decompose_project_spec(spec_text: str, max_unit_chars: int = 480) -> list[SpecUnit]:
    """Decompose a short prompt or long multi-section spec into bounded ``SpecUnit``s.

    Works for both one-liners ("Make me a fastapi backend for a bookstore") and
    long multi-thousand-word PRDs/specs by splitting on headings, blank lines, or
    sentence boundaries so each unit retrieves a tight, high-signal TurnGraph slice.
    """
    clean = spec_text.strip()
    if not clean:
        return []

    raw_blocks = [b.strip() for b in clean.split("\n\n") if b.strip()]
    units: list[SpecUnit] = []
    idx = 0
    for block in raw_blocks:
        if len(block) <= max_unit_chars:
            chunks = [block]
        else:
            chunks = []
            cur: list[str] = []
            cur_len = 0
            for line in block.splitlines():
                if cur_len + len(line) + 1 > max_unit_chars and cur:
                    chunks.append("\n".join(cur))
                    cur = [line]
                    cur_len = len(line)
                else:
                    cur.append(line)
                    cur_len += len(line) + 1
            if cur:
                chunks.append("\n".join(cur))

        for chunk in chunks:
            idx += 1
            first_line = chunk.splitlines()[0].lstrip("#-* ").strip()[:80]
            toks = tuple(_tokenize(chunk))
            units.append(
                SpecUnit(
                    unit_id=f"spec_{idx:03d}",
                    title=first_line or f"unit_{idx}",
                    text=chunk,
                    tokens=toks,
                )
            )
    return units


class CodeEngram:
    """Persistent, auditable, language-agnostic symbol engram for Rebar."""

    def __init__(
        self,
        *,
        registry: LanguageRegistry | None = None,
        audit_path: pathlib.Path | None = None,
    ) -> None:
        self.registry = registry or DEFAULT_LANGUAGE_REGISTRY
        self.audit_path = audit_path
        self.entries: dict[str, EngramEntry] = {}
        self.ngram_index: dict[str, set[str]] = defaultdict(set)
        self.vectors: dict[str, Counter[str]] = {}
        self.calls: dict[str, set[str]] = defaultdict(set)
        self.called_by: dict[str, set[str]] = defaultdict(set)
        self._name_to_entry_ids: dict[str, set[str]] = defaultdict(set)
        self.audit_log: list[AuditEvent] = []

    def _add_call_edge(self, caller: str, callee: str) -> None:
        if not caller or not callee or caller == callee:
            return
        self.calls[caller].add(callee)
        self.called_by[callee].add(caller)

    def _emit_audit(self, event: str, elapsed_ms: float, payload: dict[str, Any]) -> AuditEvent:
        rec = AuditEvent(event=event, ts=time.time(), elapsed_ms=round(elapsed_ms, 3), payload=payload)
        self.audit_log.append(rec)
        _LOG.info("code_engram.%s elapsed_ms=%.3f %s", event, rec.elapsed_ms, payload)
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "event": rec.event,
                            "ts": rec.ts,
                            "elapsed_ms": rec.elapsed_ms,
                            "payload": rec.payload,
                        }
                    )
                    + "\n"
                )
        return rec

    def index_source(self, source: str, *, filename: str, language: str = "") -> int:
        """Index a single source string into the engram."""
        spec = self.registry.detect(filename=filename, language=language)
        try:
            symbols = spec.extract_symbols(source, filename)
        except SyntaxError:
            return 0
        lines = source.splitlines()
        ordered = sorted(symbols, key=lambda s: s.lineno)
        added = 0
        for idx, sym in enumerate(ordered):
            raw_key = f"{spec.name}:{filename}:{sym.lineno}:{sym.name}"
            eid = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:12]
            entry = EngramEntry(
                entry_id=eid,
                language=spec.name,
                kind=sym.kind,
                name=sym.name,
                signature=sym.signature,
                docstring=sym.docstring,
                file=filename,
                lineno=sym.lineno,
                params=tuple(sym.params),
                call_sites=tuple(sym.call_sites[:2]),
            )
            self._add_entry(entry)
            body_start = max(sym.lineno, 0)
            body_end = ordered[idx + 1].lineno - 1 if idx + 1 < len(ordered) else len(lines)
            if body_start < body_end:
                body_text = "\n".join(lines[body_start:body_end])
                for callee in _extract_callees(body_text):
                    self._add_call_edge(sym.name, callee)
            added += 1
        return added

    def _add_entry(self, entry: EngramEntry) -> None:
        self.entries[entry.entry_id] = entry
        self._name_to_entry_ids[entry.name].add(entry.entry_id)
        for gram in extract_8grams(entry.name):
            self.ngram_index[gram].add(entry.entry_id)
        for p in entry.params:
            for gram in extract_8grams(str(p.get("name", ""))):
                self.ngram_index[gram].add(entry.entry_id)
        vec_text = f"{entry.language} {entry.name} {entry.signature} {entry.docstring} {entry.file}"
        self.vectors[entry.entry_id] = Counter(_tokenize(vec_text))
        for site in entry.call_sites:
            for callee in _extract_callees(site):
                self._add_call_edge(entry.name, callee)

    def call_graph_neighbors(self, symbol_name: str, *, hops: int = 2) -> dict[str, list[str]]:
        """Return cycle-safe BFS ``calls`` and ``called_by`` neighbors up to ``hops`` hops."""
        def _bfs(adj: dict[str, set[str]]) -> list[str]:
            if hops <= 0:
                return []
            visited: set[str] = {symbol_name}
            frontier: set[str] = {symbol_name}
            out: list[str] = []
            for _ in range(hops):
                next_frontier: set[str] = set()
                for node in sorted(frontier):
                    for nxt in sorted(adj.get(node, ())):
                        if nxt not in visited:
                            visited.add(nxt)
                            next_frontier.add(nxt)
                            out.append(nxt)
                if not next_frontier:
                    break
                frontier = next_frontier
            return out

        return {
            "calls": _bfs(self.calls),
            "called_by": _bfs(self.called_by),
        }

    def inject_call_neighborhood(
        self,
        symbol_name: str,
        graph: TurnGraph,
        *,
        hops: int = 2,
        for_: str = "",
        move: str = "code_engram",
    ) -> dict[str, Any]:
        """Commit up to ``hops``-hop caller/callee symbols as ``TurnGraph`` evidence nodes."""
        t0 = time.perf_counter()
        neighbors = self.call_graph_neighbors(symbol_name, hops=hops)
        injected_node_ids: list[str] = []
        seen_keys: set[tuple[str, str]] = set()

        for relation in ("calls", "called_by"):
            for nbr_name in neighbors[relation]:
                eids = sorted(self._name_to_entry_ids.get(nbr_name, ()))
                if eids:
                    for eid in eids:
                        key = (relation, eid)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        entry = self.entries[eid]
                        nid = graph.add(
                            "evidence",
                            {
                                "subtype": "code_engram_call_graph",
                                "relation": relation,
                                "anchor_symbol": symbol_name,
                                "engram_id": entry.entry_id,
                                "language": entry.language,
                                "kind": f"{entry.language}_{entry.kind}",
                                "name": entry.name,
                                "signature": entry.signature,
                                "docstring": entry.docstring,
                                "file": entry.file,
                                "lineno": entry.lineno,
                                "role_tokens": [relation, entry.kind, entry.name, entry.language],
                            },
                            move=move,
                            for_=for_,
                        )
                        injected_node_ids.append(nid)
                else:
                    key = (relation, f"external:{nbr_name}")
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    nid = graph.add(
                        "evidence",
                        {
                            "subtype": "code_engram_call_graph",
                            "relation": relation,
                            "anchor_symbol": symbol_name,
                            "name": nbr_name,
                            "role_tokens": [relation, nbr_name],
                        },
                        move=move,
                        for_=for_,
                    )
                    injected_node_ids.append(nid)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = {
            "symbol": symbol_name,
            "hops": hops,
            "calls": neighbors["calls"],
            "called_by": neighbors["called_by"],
            "injected_nodes": len(injected_node_ids),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        self._emit_audit("inject_call_neighborhood", elapsed_ms, summary)
        return {
            "symbol": symbol_name,
            "neighbors": neighbors,
            "injected_node_ids": injected_node_ids,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def index_directory(
        self,
        root: str | pathlib.Path,
        *,
        extensions: Sequence[str] | None = None,
        max_files: int = 5000,
    ) -> dict[str, Any]:
        """Walk a project or ``.venv``/``node_modules`` tree and index all supported files."""
        root_path = pathlib.Path(root)
        ext_filter = {e.lower().lstrip(".") for e in extensions} if extensions else None
        t0 = time.perf_counter()
        tracemalloc.start()
        files_scanned = 0
        symbols_added = 0

        for path in root_path.rglob("*"):
            if files_scanned >= max_files:
                break
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            ext = path.suffix.lower().lstrip(".")
            if not ext:
                continue
            if ext_filter is not None and ext not in ext_filter:
                continue
            spec = self.registry.detect(filename=path.name)
            if spec.name == "generic" and ext_filter is None:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            files_scanned += 1
            rel = str(path.relative_to(root_path))
            symbols_added += self.index_source(text, filename=rel, language=spec.name)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "root": str(root_path),
            "files_scanned": files_scanned,
            "symbols_added": symbols_added,
            "total_entries": len(self.entries),
            "elapsed_ms": round(elapsed_ms, 2),
            "peak_mem_mb": round(peak_bytes / (1024 * 1024), 3),
        }
        self._emit_audit("index_directory", elapsed_ms, stats)
        return stats

    def query(self, text: str, *, top_k: int = 8, language: str = "") -> list[tuple[EngramEntry, float]]:
        """Retrieve top-K matching symbols using 8-gram recall + cosine rerank."""
        t0 = time.perf_counter()
        q_tokens = _tokenize(text)
        q_vec = Counter(q_tokens)

        lang_filter = language.strip().lower()
        candidate_ids: set[str] = set()
        for tok in q_tokens:
            for gram in extract_8grams(tok):
                candidate_ids.update(self.ngram_index.get(gram, ()))
        if lang_filter:
            candidate_ids = {eid for eid in candidate_ids if self.entries[eid].language == lang_filter}
        if not candidate_ids:
            candidate_ids = (
                {eid for eid, e in self.entries.items() if e.language == lang_filter}
                if lang_filter
                else set(self.entries.keys())
            )

        scored: list[tuple[EngramEntry, float]] = []
        for eid in candidate_ids:
            entry = self.entries[eid]
            sim = _cosine(q_vec, self.vectors[eid])
            if entry.name.lower() in text.lower():
                sim += 0.35
            if sim > 0.0:
                scored.append((entry, round(sim, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[:top_k]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._emit_audit(
            "query",
            elapsed_ms,
            {
                "query_preview": text[:80],
                "language": lang_filter or "any",
                "candidates": len(candidate_ids),
                "returned": len(top),
                "top_symbols": [e.signature for e, _ in top[:5]],
            },
        )
        return top

    def inject_for_spec(
        self,
        spec_text: str,
        graph: TurnGraph,
        *,
        req_id: str,
        top_k_per_unit: int = 5,
        language: str = "",
        move: str = "code_engram",
    ) -> dict[str, Any]:
        """Decompose a short prompt or long spec and inject top-K engram symbols into TurnGraph."""
        t0 = time.perf_counter()
        units = decompose_project_spec(spec_text)
        seen_eids: set[str] = set()
        injected_node_ids: list[str] = []
        unit_node_ids: list[str] = []

        for unit in units:
            unit_nid = graph.add(
                "evidence",
                {
                    "subtype": "spec_unit",
                    "unit_id": unit.unit_id,
                    "title": unit.title,
                    "text": unit.text,
                },
                move=f"{move}:spec",
                for_=req_id,
            )
            unit_node_ids.append(unit_nid)

            hits = self.query(unit.text, top_k=top_k_per_unit, language=language)
            for entry, score in hits:
                if entry.entry_id in seen_eids:
                    continue
                seen_eids.add(entry.entry_id)
                nid = graph.add(
                    "evidence",
                    {
                        "subtype": "code_engram",
                        "engram_id": entry.entry_id,
                        "language": entry.language,
                        "kind": f"{entry.language}_{entry.kind}",
                        "name": entry.name,
                        "signature": entry.signature,
                        "docstring": entry.docstring,
                        "file": entry.file,
                        "lineno": entry.lineno,
                        "score": score,
                        "role_tokens": [entry.kind, entry.name, entry.language],
                    },
                    move=move,
                    for_=unit_nid,
                )
                injected_node_ids.append(nid)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = {
            "units": len(units),
            "injected_symbols": len(injected_node_ids),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        self._emit_audit("inject_for_spec", elapsed_ms, summary)
        return {
            "units": units,
            "unit_node_ids": unit_node_ids,
            "injected_node_ids": injected_node_ids,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def save(self, path: pathlib.Path) -> int:
        """Persist the Code Engram to a compact JSONL file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for e in self.entries.values():
                f.write(
                    json.dumps(
                        {
                            "entry_id": e.entry_id,
                            "language": e.language,
                            "kind": e.kind,
                            "name": e.name,
                            "signature": e.signature,
                            "docstring": e.docstring,
                            "file": e.file,
                            "lineno": e.lineno,
                            "params": list(e.params),
                            "call_sites": list(e.call_sites),
                        }
                    )
                    + "\n"
                )
        return path.stat().st_size

    @classmethod
    def load(
        cls,
        path: pathlib.Path,
        *,
        registry: LanguageRegistry | None = None,
        audit_path: pathlib.Path | None = None,
    ) -> "CodeEngram":
        engram = cls(registry=registry, audit_path=audit_path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            engram._add_entry(
                EngramEntry(
                    entry_id=row["entry_id"],
                    language=row["language"],
                    kind=row["kind"],
                    name=row["name"],
                    signature=row["signature"],
                    docstring=row["docstring"],
                    file=row["file"],
                    lineno=int(row["lineno"]),
                    params=tuple(row.get("params", ())),
                    call_sites=tuple(row.get("call_sites", ())),
                )
            )
        return engram
