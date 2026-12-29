"""Opt-in set-level tool selector for the BFCL runner.

The neural shortlist orders single tools.  This lever asks the set-level organ
(``organ-rs/src/toolset.rs``) which *set* of tools a request needs and uses
that joint evidence to reorder - and, with a strong margin, extend - the
shortlist.  It is off unless ``REBAR_TOOLSET_SELECT=1`` and a trained model is
present (``REBAR_TOOLSET_MODEL``, default ``models/toolset/toolset.bin``).

Zero-loss shape: reordering keeps every name the neural shortlist already
kept, so shortlist recall cannot fall.  A name outside the shortlist is added
only when the organ scores it above *every* kept tool, and at most one is
added, so the planner's candidate set grows by at most one.  Every failure is
counted and warned about instead of silently falling back.
"""
from __future__ import annotations

import sys
import threading

enabled = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.toolset_select', 'enabled')
from_env = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.toolset_select', 'from_env')
spec_tokens = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.toolset_select', 'spec_tokens')
text_tokens = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.toolset_select', 'text_tokens')

_SELECTOR = None
_TRIED = False
_LOCK = threading.Lock()

_STATS = {"attempts": 0, "failures": 0, "reordered": 0, "expanded": 0,
          "reasons": {}}


def _stats():
    return {"attempts": _STATS["attempts"], "failures": _STATS["failures"],
            "reordered": _STATS["reordered"], "expanded": _STATS["expanded"],
            "reasons": dict(_STATS["reasons"])}


def _reset_stats():
    _STATS.update({"attempts": 0, "failures": 0, "reordered": 0,
                   "expanded": 0, "reasons": {}})


def _failed(reason):
    _STATS["failures"] += 1
    reasons = _STATS["reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    print("WARN toolset shortlist failed (%s); keeping the neural shortlist"
          % reason, file=sys.stderr)


def _selector():
    """The cached selector, or None when disabled/unavailable/unloadable."""
    global _SELECTOR, _TRIED
    if _TRIED:
        return _SELECTOR
    with _LOCK:
        if _TRIED:
            return _SELECTOR
        _TRIED = True
        if not enabled():
            return None
        try:
            _SELECTOR = from_env()
        except Exception as exc:  # an optional lever must not break a run
            _failed("%s: %s" % (type(exc).__name__, str(exc)[:120]))
            _SELECTOR = None
    return _SELECTOR


def _shortlist_k(category):
    from bfcl_shortlist import _neural_shortlist_k
    return _neural_shortlist_k(category)


def _toolset_shortlist(query, specs, category, keep):
    """Reorder (and at most +1 extend) the shortlist by joint set evidence.

    ``keep`` is the neural shortlist's ordered names; the return value keeps
    every one of them.  Ordering within the set is what the planner reads as
    tool indexes, and the set-level score decides it.
    """
    sel = _selector()
    if sel is None or not keep:
        return keep
    _STATS["attempts"] += 1
    try:
        q = text_tokens(query)
        ids = {}
        name_of = {}
        for name, entry in specs.items():
            tid = sel.intern_spec(entry)
            ids[name] = tid
            name_of[tid] = name
        menu = [ids[name] for name in specs]
        k = max(1, min(_shortlist_k(category), len(menu)))
        ranked = sel.rank(q, menu, k=k, beam=8)
        keep_set = set(keep)
        by_name = {name_of[tid]: float(score) for tid, score in ranked}
        # Reorder only by a real score difference; equal scores keep the
        # neural shortlist's order, which carries lexical evidence this
        # set-level organ does not see.
        ordered = [name for name in keep
                   if name in by_name or name in keep_set]
        ordered.sort(key=lambda name: (-by_name.get(name, float("-inf")),
                                       list(keep).index(name)))
        if ordered != list(keep):
            _STATS["reordered"] += 1
        # Extension gate: only a name the organ scores above every kept
        # tool, only for multi-call categories, and at most one.
        if ("multiple" in category or "parallel" in category) and len(menu) > k:
            kept_scores = [by_name[name] for name in keep
                           if name in by_name]
            ceiling = max(kept_scores) if kept_scores else float("inf")
            for tid, score in ranked:
                name = name_of[tid]
                if name not in keep_set and score > ceiling:
                    ordered.append(name)
                    _STATS["expanded"] += 1
                    break
        return ordered
    except Exception as exc:
        _failed("%s: %s" % (type(exc).__name__, str(exc)[:120]))
        return keep
