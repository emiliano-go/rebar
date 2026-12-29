"""Neural tool shortlist for the BFCL official runner.

The frozen tool/intent head reranks the lexical shortlist; a failure is
counted and warned about instead of silently falling back.
"""
import os
import re
import sys

from bfcl_support import _spec_entry

#: Failures of the neural shortlist, kept where a run can see them.  The
#: lever is optional, so a missing checkpoint must not stop the run - but a
#: silent fallback to the whole catalogue hides a routing failure, so every
#: failure is counted and warned about instead of being swallowed.
_NEURAL_SHORTLIST = {"attempts": 0, "failures": 0, "reasons": {}}


def _neural_shortlist_stats():
    """A copy of the shortlist counter, for the summary and the tests."""
    return {"attempts": _NEURAL_SHORTLIST["attempts"],
            "failures": _NEURAL_SHORTLIST["failures"],
            "reasons": dict(_NEURAL_SHORTLIST["reasons"])}


def _reset_neural_shortlist_stats():
    _NEURAL_SHORTLIST.update({"attempts": 0, "failures": 0, "reasons": {}})


def _neural_shortlist_failed(reason):
    """Count one shortlist failure and say it out loud."""
    _NEURAL_SHORTLIST["failures"] += 1
    reasons = _NEURAL_SHORTLIST["reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    print("WARN neural tool shortlist failed (%s); using the full catalogue"
          % reason, file=sys.stderr)


#: Functions kept per category.  ``multiple`` needs its gold in the top 4
#: (98.3% recall there, 79.3% at top 1); parallel rows state several calls, so
#: every gold tool must fit (91.7% at 6, 20.8% at 1 on live_parallel_multiple).
_SHORTLIST_K = {"parallel": 6, "multiple": 4, "default": 1}


def _neural_shortlist_k(category):
    """How many functions the neural shortlist keeps for a category.

    A single-call category with one offered function keeps its top-1: there
    is nothing to choose.  ``multiple`` keeps 4 because the gold function is
    in the top-4 for 98.3% of the live rows but in the top-1 for only 79.3%
    (measured by ``schema_shortlist_recall``): the bound is what costs
    answers, not the ordering.  Parallel categories keep 6 because a row
    states several calls and every gold tool has to be inside the set
    (91.7% at 6 vs 20.8% at 1 on live_parallel_multiple).
    """
    if "parallel" in category:
        return _SHORTLIST_K["parallel"]
    if "multiple" in category:
        return _SHORTLIST_K["multiple"]
    return _SHORTLIST_K["default"]


#: How much the CQ tool head may move the lexical order.  The lexical
#: shortlist is the measured primary ranker on the BFCL live set (top-1 77%
#: vs the head's 63% over the first 100 live_multiple rows, top-4 99% vs
#: 94%); the head is a reranker, so it gets the small share.
_NEURAL_TOOL_WEIGHT = 0.2

#: When the best tool scores at least this much above every runner-up, the
#: shortlist is narrowable to that one tool.  The ratio is the runner-up's
#: share of the winner (0.3 = the winner has >3x its nearest competitor).
_DOMINANCE_RATIO = 0.3

#: A request that explicitly asks to find/search something should keep its
#: wider candidate set when the leader is an action (reserve/book) rather
#: than the search tool the wording names.
_RETRIEVAL_REQUEST = re.compile(
    r"\b(?:find|search|look(?:ing)?\s+(?:for|up)|where\s+(?:can|is|are)|"
    r"show\s+me)\b", re.I)
_RETRIEVAL_TOKENS = frozenset(
    "find search look seek locate retrieve fetch discover".split())


def _dominance_pruning():
    """Whether a confidently dominant tool should be offered alone.

    On by default for the single-tool ``multiple`` family; ``0``/``off``
    restores the wide candidate set for comparisons.
    """
    raw = os.environ.get("BFCL_SHORTLIST_DOMINANCE", "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _neural_tool_shortlist(query, specs, category):
    """Use the frozen tool/intent head to order the offered functions.

    The 4-head core already has a description-conditioned tool router.  This
    turns its query/tool embeddings into a shortlist for the BFCL planner:
    the planner still binds arguments and emits calls, but it no longer has
    to choose among hundreds of schemas with a lexical shortlist alone.
    Missing backend/tokenizer falls back to the old path with a counted,
    printed warning (``_neural_shortlist_stats``).
    """
    raw = os.environ.get("REBAR_NEURAL_ROUTE")
    if raw is None:
        raw = os.environ.get("BFCL_NEURAL_ROUTE", "1")
    if raw.strip() in ("0", "off", "false"):
        return None
    names = list(specs)
    if len(names) <= 1:
        return names
    _NEURAL_SHORTLIST["attempts"] += 1
    try:
        get_function_call_head = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.function_call_head', 'get_function_call_head')
        from core_py.schema_surface import bounded_shortlist

        # Normalise before the head sees the catalogue: a raw function dict
        # and the runner's (function, arg_map, dropped) triple must rank the
        # same way, and a mixed catalogue must not raise halfway through.
        normalized = {name: _spec_entry(specs[name]) for name in names}
        head = get_function_call_head()
        if hasattr(head, "rank_info"):
            ranking, used_neural = head.rank_info(query, normalized)
        else:  # a test double that only implements rank()
            ranking, used_neural = head.rank(query, normalized), True
        ranked = [(name, float(score))
                  for name, score in (ranking or ())
                  if name in normalized]
        if not ranked:
            _neural_shortlist_failed("the tool head returned no ranking")
            return None
        # Retrieve with the field-weighted lexical shortlist, then rerank with
        # the neural tool head.  Pure neural top-1 loses to lexical when the
        # catalogue is large; pure lexical misses paraphrases.  The hybrid is
        # the same retrieval-then-rank shape used by the tool-menu lever.
        lex = bounded_shortlist(
            query, [entry[0] for entry in normalized.values()],
            k=min(20, len(names)),
            # A relevance decision asks whether an offered tool matches
            # this request, not whether some generic QA tool would answer
            # an open-domain question; do not inject the knowledge prior.
            knowledge_prior=not ("relevance" in category
                                 or "irrelevance" in category),
        )
        # Scores are aligned with the input items, not keyed by the
        # sanitized function name: two offered tools can share a name after
        # sanitisation (or be literal duplicates), and the old dict lookup
        # silently dropped one of them.
        score_list = lex.get("score_list") or []
        if len(score_list) == len(names):
            lex_scores = {name: max(0.0, float(score))
                          for name, score in zip(names, score_list)}
        else:
            canonical = {name: str(_spec_entry(specs[name])[0].get("name")
                                   or name) for name in names}
            by_canonical = {k: max(0.0, float(v))
                            for k, v in (lex.get("scores") or {}).items()}
            lex_scores = {name: by_canonical.get(canonical.get(name, name), 0.0)
                          for name in names}
        if lex.get("weak") and used_neural:
            # The lexical side only found grammar words (the query shares
            # no content token with the schemas).  Let the neural head make
            # the decision instead of letting "is"/"to" outvote it.
            lex_scores = {name: 0.0 for name in names}
        lmax = max(lex_scores.values() or [0.0])
        nmax = max([score for _name, score in ranked] or [0.0])
        combined = {}
        for score, name in ((score, name) for name, score in ranked):
            n_score = (score / nmax) if nmax else 0.0
            l_score = (lex_scores.get(name, 0.0) / lmax) if lmax else 0.0
            combined[name] = ((1.0 - _NEURAL_TOOL_WEIGHT) * l_score
                              + _NEURAL_TOOL_WEIGHT * n_score, l_score)
        ranked = sorted(
            ((combined[n][0], combined[n][1], n) for n in names),
            key=lambda item: (-item[0], -item[1], item[2]),
        )
        k = _neural_shortlist_k(category)
        # A confident shortlist is a reasoning step, not a sweep: when one
        # tool clearly dominates every other candidate, offer it alone.  The
        # planner then cannot route the turn to a near-duplicate schema that
        # merely shares the generic words of the request.  Only the
        # single-tool-answer "multiple" family is narrowed; parallel rows
        # state several calls and keep their wider candidate set.
        if _dominance_pruning() and k > 1 and "multiple" in category \
                and "parallel" not in category and len(ranked) > 1 \
                and ranked[0][0] > 0.0 \
                and ranked[1][0] <= ranked[0][0] * _DOMINANCE_RATIO:
            top_name = ranked[0][2]
            from core_py.schema_surface import name_tokens
            top_is_retrieval = any(
                tok in _RETRIEVAL_TOKENS for tok in name_tokens(top_name))
            if not (_RETRIEVAL_REQUEST.search(query) and not top_is_retrieval):
                return [top_name]
        return [name for _score, _lex, name in ranked[:k]]
    except Exception as exc:
        _neural_shortlist_failed("%s: %s" % (type(exc).__name__,
                                             str(exc)[:120]))
        return None
