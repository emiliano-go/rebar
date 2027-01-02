# Proven in proofs/RebarWriter.lean
"""Hybrid BM25 + Dense Hash-Vector + Personalized PageRank Code Index.

Deterministic, zero-external-DB repository localization engine for Rebar's
coding stack:
1. Content-hash incremental file sync (only re-indexes modified files).
2. BM25 lexical scoring over AST symbol names, signatures, and docstrings.
3. Dense normalized n-gram projection vectors for semantic/paraphrase recall.
4. Reciprocal Rank Fusion (RRF) combining BM25 + dense cosine + PageRank
   centrality over the directed symbol call/import graph.
5. Grounded line-range citations (`filepath:start_line-end_line`) injected
   directly into ``TurnGraph``.
"""
from __future__ import annotations

import ast
import hashlib
import math
import pathlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from organ.graph.turn_graph import TurnGraph

_IDENT_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _tokenize_code(text: str) -> list[str]:
    """Split snake_case and camelCase identifiers into lowercase tokens."""
    out: list[str] = []
    for raw in _IDENT_SPLIT_RE.findall(text):
        for piece in raw.split("_"):
            if not piece:
                continue
            for sub in _CAMEL_RE.split(piece):
                if sub:
                    out.append(sub.lower())
    return out


def _dense_embed(tokens: list[str], dim: int = 128) -> np.ndarray:
    """Deterministic signed random-projection char-trigram + token embedding."""
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec
    for tok in tokens:
        grams = [tok]
        if len(tok) >= 3:
            grams.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


@dataclass(frozen=True)
class SymbolRecord:
    symbol_id: str
    name: str
    kind: str
    file_path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    calls: tuple[str, ...] = ()
    tokens: tuple[str, ...] = ()

    @property
    def citation(self) -> str:
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


@dataclass
class HybridCodeIndex:
    """Incremental BM25 + Dense Vector + PageRank code localization index."""

    dim: int = 128
    _file_hashes: dict[str, str] = field(default_factory=dict)
    _symbols: dict[str, SymbolRecord] = field(default_factory=dict)
    _file_symbols: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    _vectors: dict[str, np.ndarray] = field(default_factory=dict)
    _pagerank: dict[str, float] = field(default_factory=dict)
    _dirty_graph: bool = True

    def sync_file(self, path: pathlib.Path, *, root: pathlib.Path | None = None) -> bool:
        """Incrementally parse and index a Python file if its SHA-256 changed."""
        p = pathlib.Path(path)
        if not p.is_file():
            return False
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        rel = str(p.relative_to(root)) if root is not None else str(p)
        if self._file_hashes.get(rel) == digest:
            return False

        # Remove stale symbols for this file
        for old_sid in self._file_symbols.pop(rel, []):
            self._symbols.pop(old_sid, None)
            self._vectors.pop(old_sid, None)

        text = raw.decode("utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            self._file_hashes[rel] = digest
            self._dirty_graph = True
            return True

        new_sids: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                name = node.name
                start = getattr(node, "lineno", 1)
                end = getattr(node, "end_lineno", start) or start
                doc = (ast.get_docstring(node) or "").strip()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args]
                    sig = f"def {name}({', '.join(args)})"
                else:
                    sig = f"class {name}"
                calls: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name):
                            calls.add(sub.func.id)
                        elif isinstance(sub.func, ast.Attribute):
                            calls.add(sub.func.attr)
                sid = f"{rel}::{name}:{start}"
                toks = tuple(_tokenize_code(f"{rel} {name} {sig} {doc} {' '.join(sorted(calls))}"))
                rec = SymbolRecord(
                    symbol_id=sid,
                    name=name,
                    kind=kind,
                    file_path=rel,
                    start_line=start,
                    end_line=end,
                    signature=sig,
                    docstring=doc[:240],
                    calls=tuple(sorted(calls)),
                    tokens=toks,
                )
                self._symbols[sid] = rec
                self._vectors[sid] = _dense_embed(list(toks), dim=self.dim)
                new_sids.append(sid)

        self._file_symbols[rel] = new_sids
        self._file_hashes[rel] = digest
        self._dirty_graph = True
        return True

    def sync_directory(self, root: pathlib.Path, *, glob_pattern: str = "**/*.py") -> int:
        """Incrementally sync all matching files under ``root``; returns count updated."""
        root_p = pathlib.Path(root)
        updated = 0
        for fp in sorted(root_p.glob(glob_pattern)):
            if any(part.startswith(".") or part in ("__pycache__", "node_modules") for part in fp.parts):
                continue
            if self.sync_file(fp, root=root_p):
                updated += 1
        return updated

    def _compute_pagerank(self, damping: float = 0.85, iters: int = 20) -> None:
        sids = list(self._symbols.keys())
        n = len(sids)
        if n == 0:
            self._pagerank = {}
            self._dirty_graph = False
            return

        by_name: dict[str, list[str]] = defaultdict(list)
        for sid, rec in self._symbols.items():
            by_name[rec.name].append(sid)

        out_edges: dict[str, list[str]] = {sid: [] for sid in sids}
        in_edges: dict[str, list[str]] = {sid: [] for sid in sids}
        for sid, rec in self._symbols.items():
            targets: set[str] = set()
            for callee in rec.calls:
                for tgt in by_name.get(callee, ()):
                    if tgt != sid:
                        targets.add(tgt)
            out_edges[sid] = list(targets)
            for tgt in targets:
                in_edges[tgt].append(sid)

        pr = {sid: 1.0 / n for sid in sids}
        base = (1.0 - damping) / n
        for _ in range(iters):
            nxt: dict[str, float] = {}
            for sid in sids:
                acc = 0.0
                for src in in_edges[sid]:
                    deg = len(out_edges[src])
                    if deg > 0:
                        acc += pr[src] / deg
                nxt[sid] = base + damping * acc
            pr = nxt

        max_pr = max(pr.values()) or 1.0
        self._pagerank = {sid: v / max_pr for sid, v in pr.items()}
        self._dirty_graph = False

    def search(self, query: str, *, top_k: int = 8, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Hybrid BM25 + Dense Vector + PageRank RRF search."""
        if not self._symbols:
            return []
        if self._dirty_graph:
            self._compute_pagerank()

        q_toks = _tokenize_code(query)
        if not q_toks:
            return []

        # 1. BM25 lexical scoring
        n_docs = len(self._symbols)
        df: Counter[str] = Counter()
        doc_lens: dict[str, int] = {}
        for sid, rec in self._symbols.items():
            doc_lens[sid] = max(1, len(rec.tokens))
            for t in set(rec.tokens):
                df[t] += 1
        avg_dl = sum(doc_lens.values()) / max(1, n_docs)

        k1, b = 1.5, 0.75
        bm25_scores: dict[str, float] = {}
        for sid, rec in self._symbols.items():
            tf = Counter(rec.tokens)
            score = 0.0
            dl = doc_lens[sid]
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_dl))
            bm25_scores[sid] = score

        # 2. Dense vector cosine similarity
        q_vec = _dense_embed(q_toks, dim=self.dim)
        dense_scores: dict[str, float] = {
            sid: float(np.dot(q_vec, vec)) for sid, vec in self._vectors.items()
        }

        # 3. Reciprocal Rank Fusion + PageRank centrality boost
        bm25_rank = {
            sid: rank
            for rank, (sid, _) in enumerate(
                sorted(bm25_scores.items(), key=lambda kv: (-kv[1], kv[0])), start=1
            )
        }
        dense_rank = {
            sid: rank
            for rank, (sid, _) in enumerate(
                sorted(dense_scores.items(), key=lambda kv: (-kv[1], kv[0])), start=1
            )
        }
        pr_rank = {
            sid: rank
            for rank, (sid, _) in enumerate(
                sorted(self._pagerank.items(), key=lambda kv: (-kv[1], kv[0])), start=1
            )
        }

        fused: list[tuple[float, str]] = []
        for sid in self._symbols:
            rrf = (
                1.0 / (rrf_k + bm25_rank[sid])
                + 1.0 / (rrf_k + dense_rank[sid])
                + 0.35 / (rrf_k + pr_rank[sid])
            )
            fused.append((rrf, sid))

        fused.sort(key=lambda x: (-x[0], x[1]))
        results: list[dict[str, Any]] = []
        for score, sid in fused[:top_k]:
            rec = self._symbols[sid]
            results.append(
                {
                    "symbol_id": sid,
                    "name": rec.name,
                    "kind": rec.kind,
                    "citation": rec.citation,
                    "signature": rec.signature,
                    "score": round(score, 6),
                    "bm25": round(bm25_scores[sid], 4),
                    "dense": round(dense_scores[sid], 4),
                    "pagerank": round(self._pagerank.get(sid, 0.0), 4),
                }
            )
        return results

    def inject_into_turn_graph(
        self,
        query: str,
        graph: TurnGraph,
        *,
        for_: str = "",
        top_k: int = 5,
        move: str = "code_hybrid_index",
    ) -> list[str]:
        """Inject top localized symbols with grounded line citations into ``TurnGraph``."""
        hits = self.search(query, top_k=top_k)
        node_ids: list[str] = []
        for h in hits:
            nid = graph.add(
                "evidence",
                {
                    "kind": "code_localization",
                    "symbol": h["name"],
                    "citation": h["citation"],
                    "signature": h["signature"],
                    "score": h["score"],
                    "pagerank": h["pagerank"],
                },
                for_=for_ or None,
                move=move,
            )
            node_ids.append(nid)
        return node_ids
