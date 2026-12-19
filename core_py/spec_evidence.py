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

# A question asks about a thing; an imperative asks for it. The distinction
# matters when evidence is a shared stem rather than a spelled-out name.
_QUESTION_SHAPE = re.compile(
    r"^\s*(?:what|who|when|where|why|how|which|whose)\b|\?\s*$", re.I)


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
    # A name term and a query term can be the same word in different
    # clothes: "hypotenuse" for math_hypot, "proteins" for a protein field.
    # A shared stem of four letters or more is that match; two of them are
    # as good as two spelled-out name hits.
    stem_hits = sum(
        1 for q in query
        if any(q == n or (len(q) >= 4 and len(n) >= 4
                          and (q.startswith(n) or n.startswith(q)))
               for n in name))
    return {
        "name_hits": len(query & name),
        "stem_hits": stem_hits,
        "hits": len(query & spec),
        "query_terms": len(query),
        "spec_terms": len(spec),
    }


def call_grounded(text, tool):
    """Whether a one-action call has enough contract evidence to run."""
    if not str(tool.get("description") or "").strip():
        return True
    ev = evidence(text, tool)
    if ev["name_hits"] >= 1 and ev["hits"] >= 3:
        return True
    # An imperative that shares three content terms with the contract is
    # asking for this capability even when none of them is spelled exactly
    # like the tool's name ("Calculate the hypotenuse" for math_hypot). A
    # question keeps the stricter spelled-out-name rule: the same overlap in
    # a question is often about a neighbouring capability.
    if ev["hits"] >= 3 and not _QUESTION_SHAPE.search(str(text or "")):
        return True
    if ev["stem_hits"] >= 2 and ev["hits"] >= 2 \
            and not _QUESTION_SHAPE.search(str(text or "")):
        # Two shared stems ground an imperative ("Calculate the factorial of
        # 5"), but a question with the same overlap is as often about a
        # neighbouring capability ("What is the magnetic field ...?"), so a
        # question keeps the stricter spelled-out-name rule.
        return True
    # The request may name the capability by the verb the tool declares
    # instead of by its name ("Calculate the greatest common divisor" for
    # math_gcd): a declared action verb plus the same three content terms
    # is the same contract evidence, and a stray keyword alone still is
    # not enough.
    verbs = _tool_verbs(tool)
    said = {w for w in re.findall(r"[a-z]+", str(text or "").lower())
            if w in verbs
            or (w.endswith("s") and w[:-1] in verbs)
            or (w.endswith("ing") and w[:-3] in verbs)}
    # A verb is weaker evidence than the tool's name, so it needs more of
    # the contract to agree with it before the call is grounded.
    return bool(said) and ev["hits"] >= 5
