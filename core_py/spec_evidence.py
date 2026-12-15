"""Lexical evidence that a request is about a tool's declared contract.

A single-action tool with a description is accepted as a call only when the
request shares concrete content with that description: at least one term from
the tool's name and at least three content terms from its name, description,
or parameter names.  Generic question words and the tool's own action verbs
do not count, so "calculate" or "find" alone cannot authorize a call.

Tools without a description keep the keyword-route behaviour; a description
is an extra contract to honor, not a requirement to invent one.
"""
import re

_STOP = set(
    "what which where when why how who whose does did doing is are was were be "
    "been the this that these those a an of for and or but to in on at by with "
    "from about into over under my your our their his her its i you he she it "
    "we they me him them us please tell explain describe show list mean means "
    "work works working can could may might will would shall should not no yes "
    "if then than there here do has have had".split())


def _terms(text, stop):
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if len(w) >= 3 and w not in stop}


def _tool_verbs(tool):
    out = set()
    for values in (tool.get("verbs") or {}).values():
        out.update(str(v).lower() for v in values)
    return out


def evidence(text, tool):
    """{name_hits, hits, query_terms, spec_terms} for one tool."""
    stop = _STOP | _tool_verbs(tool)
    query = _terms(text, stop)
    name = _terms(str(tool.get("name", "")).replace("_", " "), stop)
    fields = _terms(" ".join((tool.get("fields") or {}).keys()), stop)
    desc = _terms(tool.get("description", ""), stop)
    spec = name | fields | desc
    return {
        "name_hits": len(query & name),
        "hits": len(query & spec),
        "query_terms": len(query),
        "spec_terms": len(spec),
    }


def call_grounded(text, tool):
    """Whether a one-action call has enough contract evidence to run."""
    if not str(tool.get("description") or "").strip():
        return True
    ev = evidence(text, tool)
    return ev["name_hits"] >= 1 and ev["hits"] >= 3
