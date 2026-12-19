"""Capability filtering, discover/search and shortlist entry points."""
import re
from .primitives import URL, _fn, _stem_tokens
from .policy import MUTATING_WORDS, _reads_only, _writes_by_schema
from .ranking import _CATALOGUE, _apply_reranker, _catalogue_on, _name_coverage_ratio, _name_hits, _score, _shortlist_legacy

def _capability_ok(f, required):
    """Does this function satisfy every requested capability?

    ``read`` reuses the shipped policy classification (a reader-shaped
    name with no write-shaped required argument); ``write`` requires
    positive mutating evidence (a write-shaped required argument or a
    mutating name word). Any other capability is a verbatim stemmed
    token that must appear in the tool's own name or description -
    derived from the spec, never from a word list.
    """
    if not required:
        return True
    hay = None
    for req in required:
        r = str(req).strip().lower()
        if r in ("read", "readonly", "read_only", "reads"):
            if not (_reads_only(f) and not _writes_by_schema(f)):
                return False
        elif r in ("write", "writer", "mutate", "mutating"):
            name_words = set(re.split(r"[^a-z]+", (f.get("name") or "").lower()))
            if not (_writes_by_schema(f) or (name_words & MUTATING_WORDS)):
                return False
        else:
            if hay is None:
                hay = (_stem_tokens(f.get("name"))
                       | _stem_tokens(f.get("description")))
            rt = _stem_tokens(r)
            if rt and not rt <= hay:
                return False
    return True

def discover(text, tools, max_k=10, required_capabilities=None):
    """Progressive discovery over the offered catalogue.

    Returns (ranked, delta): ranked is an adaptive-depth list of
    (score, name_hits, name, fn, hits) tuples with score > 0, delta
    reports catalogue changes since the previous call
    (added/removed/changed tool names) so callers can surface
    tool-list notifications. ``required_capabilities`` filters the
    catalogue before ranking (standalone search_tools operation).
    REBAR_MCP_CATALOGUE=0 restores the legacy fixed-depth behaviour.
    """
    fns = []
    for t in tools or []:
        f = _fn(t)
        if f is not None:
            fns.append(f)
    if not _catalogue_on():
        low = (text or "").lower()
        pool = [f for f in fns if _capability_ok(f, required_capabilities)]
        cands = _shortlist_legacy(text, pool, k=5)
        ranked = sorted(((_score(f, text, low), _name_hits(f, low),
                          f["name"], f, 99) for f in cands),
                        key=lambda r: (-r[0], -r[1], r[2]))
        return [r for r in ranked if r[0] > 0], {"added": [], "removed": [],
                                                  "changed": []}
    delta = _CATALOGUE.update(fns)
    only = None
    if required_capabilities:
        only = {f["name"] for f in fns
                if _capability_ok(f, required_capabilities)}
    ranked = _CATALOGUE.search(text, max_k=max_k, only_names=only)
    ranked = _apply_reranker(ranked)
    if ranked:
        # The learned reranker sees a fixed feature vector. Give the tool-name
        # context a final, bounded say when candidates are close: the noun in
        # "search github repositories" must separate search_repositories from
        # search_issues even if every shared verb scored the same.
        top = max(r[0] for r in ranked)
        close = [r for r in ranked if r[0] >= top - 0.30]
        coverage = {r[2]: _name_coverage_ratio(r[3], text) for r in close}
        _url = URL.search(text or "")
        if any(coverage.values()) or _url:
            adjusted = []
            for r in ranked:
                ratio = coverage.get(r[2], 0.0)
                bonus = 0.40 * ratio + (0.15 if ratio >= 0.999 else 0.0)
                if _url:
                    # argument-shape evidence: a URL can only be the value of
                    # a parameter that requires one, so a tool with a required
                    # `url` outranks a same-named neighbour that takes a target
                    _params = r[3].get("parameters") or {}
                    _req = {str(x).lower()
                            for x in _params.get("required") or []}
                    if "url" in _req:
                        bonus += 0.5
                adjusted.append((r[0] + bonus, r[1], r[2], r[3], r[4]))
            adjusted.sort(key=lambda r: (-r[0], -r[1], r[2]))
            ranked = adjusted
    return ranked, delta

def search_tools(query, tools, required_capabilities=None, limit=10):
    """The internal discovery operation from the roadmap design.

    JSON-shaped in, JSON-shaped out: ranked candidate names with
    scores, plus the catalogue delta since the previous call.
    """
    ranked, delta = discover(query, tools, max_k=limit,
                             required_capabilities=required_capabilities)
    return {
        "operation": "search_tools",
        "query": query,
        "required_capabilities": list(required_capabilities or []),
        "limit": limit,
        "results": [{"name": r[2], "score": r[0], "name_hits": r[1]}
                    for r in ranked],
        "delta": delta,
    }

def shortlist(text, tools, k=10):
    """The few offered functions this turn could plausibly mean.

    Catalogue-backed (see discover()): field-weighted lexical/BM25
    scoring over names, descriptions, schema parameters, examples and
    capabilities, with adaptive depth instead of a fixed five. A
    request sharing no evidence with any tool still yields an empty
    shortlist, so the turn abstains instead of calling something wild.
    ``k`` caps the adaptive depth for legacy callers.
    """
    ranked, _delta = discover(text, tools, max_k=k)
    return [r[3] for r in ranked]
