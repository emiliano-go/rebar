"""Deterministic lexical tool-retrieval organ for the pipeline planner.

Uses IDF across offered schemas and includes parameter descriptions, so
boilerplate domain descriptions do not drown out discriminative parameter
semantics (e.g. hidden-file flags vs file-name arguments).
"""
from __future__ import annotations

import math
import re
from collections import Counter


def _tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _doc_parts(spec):
    name = str(spec.get("name") or "")
    params = spec.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    parts = [name, str(spec.get("description") or "")]
    for k, v in (props or {}).items():
        if isinstance(v, dict):
            parts.append(f"{k} {v.get('description', '')}")
        else:
            parts.append(str(k))
    return parts


def _doc_tokens(spec):
    return _tokens(" ".join(_doc_parts(spec)))


def score_tool(query, spec):
    """Single-tool lexical score (no corpus IDF); useful as a feature."""
    q = _tokens(query)
    name = str(spec.get("name") or "")
    text = " ".join(_doc_parts(spec))
    overlap = len(q & _tokens(text))
    exact = 3 if name and name.lower() in str(query or "").lower() else 0
    return float(overlap + exact)


def retrieve_specs(query, specs, top_k=10):
    """Return the top-k schema documents by IDF lexical/schema overlap."""
    items = list((specs or {}).items())
    if not items:
        return {}
    q = _tokens(query)
    docs = {name: _doc_tokens(spec) for name, spec in items}
    df = Counter()
    for toks in docs.values():
        for t in toks:
            df[t] += 1
    N = len(items)
    scored = []
    qlow = str(query or "").lower()
    for idx, (name, spec) in enumerate(items):
        sc = 0.0
        for t in q & docs[name]:
            sc += math.log((N + 1) / (df[t] + 1)) + 1.0
        # Exact tool-name substring is a strong signal.
        if name and name.lower() in qlow:
            sc += 3.0
        scored.append((-sc, idx, name, spec))
    scored.sort(key=lambda x: (x[0], x[1]))
    return {name: spec for _s, _i, name, spec in scored[:max(0, int(top_k))]}


def retrieve_names(query, specs, top_k=10):
    return list(retrieve_specs(query, specs, top_k=top_k).keys())
