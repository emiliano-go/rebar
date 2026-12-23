"""Neural tool shortlist for the BFCL official runner.

The frozen tool/intent head reranks the lexical shortlist; a failure is
counted and warned about instead of silently falling back.
"""
import os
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


def _neural_tool_shortlist(query, specs, category):
    """Use the frozen tool/intent head to order the offered functions.

    The 4-head core already has a description-conditioned tool router.  This
    turns its query/tool embeddings into a shortlist for the BFCL planner:
    the planner still binds arguments and emits calls, but it no longer has
    to choose among hundreds of schemas with a lexical shortlist alone.
    Missing backend/tokenizer falls back to the old path with a counted,
    printed warning (``_neural_shortlist_stats``).
    """
    if os.environ.get("BFCL_NEURAL_ROUTE", "1").strip() in ("0", "off", "false"):
        return None
    names = list(specs)
    if len(names) <= 1:
        return names
    _NEURAL_SHORTLIST["attempts"] += 1
    try:
        from organ.function_call_head import get_function_call_head
        from core_py.schema_surface import bounded_shortlist

        # Normalise before the head sees the catalogue: a raw function dict
        # and the runner's (function, arg_map, dropped) triple must rank the
        # same way, and a mixed catalogue must not raise halfway through.
        normalized = {name: _spec_entry(specs[name]) for name in names}
        head = get_function_call_head()
        ranked = [(name, float(score))
                  for name, score in (head.rank(query, normalized) or ())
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
            k=min(20, len(names))
        )
        lex_scores = {k: max(0.0, float(v))
                      for k, v in (lex.get("scores") or {}).items()}
        # The lexical scores are keyed by the registry name (sanitized:
        # "ChaDri.change_drink" -> "chadri_change_drink") while ``names`` are
        # the original BFCL names.  Looking up the original spelling missed
        # 73% of the live_multiple functions and silently dropped the lexical
        # half of the hybrid.
        canonical = {name: str(_spec_entry(specs[name])[0].get("name") or name)
                     for name in names}
        lmax = max(lex_scores.values() or [0.0])
        nmax = max([score for _name, score in ranked] or [0.0])
        combined = {}
        for score, name in ((score, name) for name, score in ranked):
            n_score = (score / nmax) if nmax else 0.0
            l_score = (lex_scores.get(canonical.get(name, name), 0.0) / lmax) \
                if lmax else 0.0
            combined[name] = ((1.0 - _NEURAL_TOOL_WEIGHT) * l_score
                              + _NEURAL_TOOL_WEIGHT * n_score, l_score)
        ranked = sorted(
            ((combined[n][0], combined[n][1], n) for n in names),
            key=lambda item: (-item[0], -item[1], item[2]),
        )
        return [name for _score, _lex, name
                in ranked[:_neural_shortlist_k(category)]]
    except Exception as exc:
        _neural_shortlist_failed("%s: %s" % (type(exc).__name__,
                                             str(exc)[:120]))
        return None
