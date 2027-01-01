"""Code Organ: projects Python ASTs, 8-gram symbol index, and docstring/signature vectors into TurnGraph.

Aligned with the append-only commit and node-integrity model in `proofs/RebarWriter.lean`.
"""
from __future__ import annotations

import ast
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from organ.graph.turn_graph import TurnGraph

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")


def extract_8grams(symbol: str) -> list[str]:
    """Return unique 8-character n-grams for a symbol (or the symbol itself if < 8 chars)."""
    s = symbol.lower()
    if len(s) <= 8:
        return [s] if s else []
    seen: dict[str, None] = {}
    for i in range(len(s) - 7):
        seen[s[i : i + 8]] = None
    return list(seen.keys())


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _cosine_sim(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _extract_call_sites(tree: ast.AST, source: str, max_per_fn: int = 2) -> dict[str, list[str]]:
    """Extract up to `max_per_fn` 1-hop call-site snippets per callee name."""
    call_sites: dict[str, list[str]] = defaultdict(list)
    lines = source.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        elif isinstance(node.func, ast.Attribute):
            callee = node.func.attr
        else:
            continue
        if len(call_sites[callee]) >= max_per_fn:
            continue
        seg = ast.get_source_segment(source, node)
        if not seg and hasattr(node, "lineno") and 1 <= node.lineno <= len(lines):
            seg = lines[node.lineno - 1].strip()
        if seg and seg not in call_sites[callee]:
            call_sites[callee].append(seg)
    return dict(call_sites)


class CodeOrgan:
    """Projects Python ASTs into TurnGraph with an 8-gram symbol index and vector search."""

    def __init__(self) -> None:
        self.ngram_index: dict[str, set[str]] = defaultdict(set)
        self.vectors: dict[str, Counter[str]] = {}
        self.records: dict[str, dict[str, Any]] = {}

    def project_source(
        self,
        source: str,
        graph: TurnGraph,
        *,
        filename: str = "<string>",
        for_: str = "",
        move: str = "code_organ",
    ) -> list[str]:
        """Parse Python source and commit function/param AST projections into `graph`."""
        tree = ast.parse(source, filename=filename)
        call_sites = _extract_call_sites(tree, source, max_per_fn=2)
        node_ids: list[str] = []

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            params = []
            for pos, arg in enumerate(node.args.args):
                params.append({
                    "name": arg.arg,
                    "pos": pos,
                    "takes": f"takes(pos={pos})",
                })

            doc = ast.get_docstring(node) or ""
            sig = f"{node.name}({', '.join(p['name'] for p in params)})"
            role_tokens = ["fn", node.name, *[p["takes"] for p in params], *[p["name"] for p in params]]

            record = {
                "status": "done",
                "kind": "python_fn",
                "file": filename,
                "name": node.name,
                "signature": sig,
                "docstring": doc,
                "params": params,
                "role_tokens": role_tokens,
                "lineno": node.lineno,
                "call_sites": call_sites.get(node.name, [])[:2],
            }
            node_id = graph.add("evidence", record, move=move, for_=for_)
            node_ids.append(node_id)

            self.records[node_id] = record
            for gram in extract_8grams(node.name):
                self.ngram_index[gram].add(node_id)
            for p in params:
                for gram in extract_8grams(p["name"]):
                    self.ngram_index[gram].add(node_id)

            self.vectors[node_id] = Counter(_tokenize(f"{sig} {doc}"))

        return node_ids

    def project_file(
        self,
        path: str | Path,
        graph: TurnGraph,
        *,
        for_: str = "",
        move: str = "code_organ",
    ) -> list[str]:
        p = Path(path)
        return self.project_source(
            p.read_text(encoding="utf-8"),
            graph,
            filename=str(p),
            for_=for_,
            move=move,
        )

    def search_8grams(self, query: str) -> list[str]:
        """Return node_ids matching the 8-grams of `query`, ordered by overlap count."""
        grams = extract_8grams(query)
        if not grams:
            return []
        scores: Counter[str] = Counter()
        for g in grams:
            for nid in self.ngram_index.get(g, ()):
                scores[nid] += 1
        return [nid for nid, _ in scores.most_common()]

    def search_vectors(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (node_id, cosine_similarity) matches over signature + docstring."""
        q_vec = Counter(_tokenize(query))
        scored = [
            (nid, _cosine_sim(q_vec, vec))
            for nid, vec in self.vectors.items()
        ]
        scored = [(nid, s) for nid, s in scored if s > 0.0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
