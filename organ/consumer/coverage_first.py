"""Coverage-first evidence: keep every retrieved session in the working set.

Retrieval returns a ranked package of sections; in a transcript archive a
session is a document and a question like "how many ... in total" needs
several of them.  The answer stage reads the package, but two habits lose
the sessions before the answer is built:

* the reader is a best-single-span decision, so the first session with a
  plausible phrase can own every top candidate slot;
* the answer triple's span is the only thing the citation layer records,
  so a mechanism that answers from the whole archive (an aggregate, a
  ledger) cites nothing at all and a multi-span answer cites one span.

This module keeps the coverage instead of the single winner:

``order_turns``   interleave the retrieved turns round-robin by session,
                  preserving each session's own order, so every session's
                  best sentence reaches the reader's candidate window
                  before any session's second one.
``pack_evidence`` the evidence package for a finished answer: the span the
                  answer came from first, then one span per retrieved
                  session in rank order, deduped and bounded.  It adds no
                  text retrieval did not return and reads no answer.
``merge_spans``   union this turn's retrieval packages so a later search
                  cannot erase sessions an earlier one found.

Each part is a switch (``REBAR_COVERAGE_FIRST``): ``off`` reproduces the
old line exactly, ``order``, ``evidence`` and ``merge`` run one part, and
``all`` runs every part.
"""
import os

MODES = ("off", "order", "evidence", "merge", "all")
DEFAULT_MODE = "all"
MAX_SESSIONS = 12
MAX_BYTES = 24000
MAX_PER_SESSION = 2
MAX_HISTORY = 8


def mode():
    raw = str(os.environ.get("REBAR_COVERAGE_FIRST", DEFAULT_MODE)
              or "off").strip().lower()
    return raw if raw in MODES else "off"


def enabled(part):
    """True when ``part`` ("order" or "evidence") is switched on."""
    got = mode()
    return got == "all" or got == part


def remember_package(ctx, pkg):
    """Keep this turn's packages so a later stage can see all of them.

    ``ranked_spans`` overwrites ``ctx["_context_package"]`` on every call:
    the last search wins and the sessions an earlier one found are gone,
    even though they were retrieved for the same question.  The history is
    bounded and cleared at the start of every turn (consumer_extract), so
    it can never carry one question's evidence into the next.
    """
    if not isinstance(ctx, dict) or not isinstance(pkg, dict):
        return
    hist = ctx.get("_pkg_history")
    if not isinstance(hist, list):
        hist = []
        ctx["_pkg_history"] = hist
    hist.append(pkg)
    del hist[:-MAX_HISTORY]


def merge_spans(spans, ctx, per_session=MAX_PER_SESSION,
                max_sessions=MAX_SESSIONS, max_bytes=MAX_BYTES):
    """The current spans plus every session earlier packages retrieved.

    One question can run several searches (a prose pass, the episodic pass,
    a plan): each is a view of the same archive, and a session found by any
    of them was found for this question.  This merges those views instead
    of letting the last search erase the earlier ones.

    The current spans come first and are never removed.  Older packages
    then contribute at most ``per_session`` spans per session, in reverse
    history order (the most recent search first), until the session or
    byte bound.  Returns ``spans`` unchanged when nothing is added.
    """
    if not isinstance(ctx, dict):
        return spans
    hist = ctx.get("_pkg_history") or []
    if len(hist) < 2:
        return spans
    filemap = ctx.get("rust_filemap") or {}
    dates = ctx.get("rust_doc_dates") or {}
    out = list(spans or [])
    have = {}
    for s in out:
        try:
            have[str(s[1])] = have.get(str(s[1]), 0) + 1
        except (TypeError, IndexError):
            continue
    used = sum(len(str(s[0])) for s in out)
    added_sessions = []
    seen = set()
    for pkg in reversed(hist):
        for ev in pkg.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            did = ev.get("doc_id")
            key = (did, ev.get("version"), ev.get("start"), ev.get("end"))
            if key in seen:
                continue
            seen.add(key)
            name = str(filemap.get(did, did))
            if have.get(name, 0) >= int(per_session):
                continue
            if (name not in added_sessions
                    and len(added_sessions) >= int(max_sessions)):
                continue
            text = ev.get("excerpt") or ""
            cost = len(text)
            if out and used + cost > int(max_bytes):
                continue
            header = "### %s (text)" % name
            date = dates.get(did)
            if date:
                header += " [session: %s]" % date
            hit = {"doc_id": did, "version": ev.get("version"),
                   "start": ev.get("start"), "end": ev.get("end"),
                   "section": ev.get("section") or "", "text": text}
            try:
                from .span_hit import SpanHit
            except ImportError:
                from span_hit import SpanHit
            out.append(SpanHit(header + "\n" + text, name, hit))
            have[name] = have.get(name, 0) + 1
            if name not in added_sessions:
                added_sessions.append(name)
            used += cost
    return out


def order_turns(turns):
    """Round-robin turns by session; within a session the order is kept.

    A turn without a file name is its own group, so a malformed record is
    never merged into a real session.  The output is a permutation: nothing
    is dropped and nothing is added.
    """
    groups, order = {}, []
    for i, turn in enumerate(turns or []):
        key = str((turn or {}).get("file") or "?%d" % i)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(turn)
    out = []
    depth = 0
    while len(out) < len(turns or []):
        for key in order:
            if depth < len(groups[key]):
                out.append(groups[key][depth])
        depth += 1
    return out


def order_candidates(scored):
    """Round-robin scored candidates by session, best candidate first.

    The reader scores every sentence of every retrieved turn and reads only
    the top ``limit``.  A session with several high-scoring sentences can
    therefore fill the window before another retrieved session's best
    sentence is considered, even when the turns were interleaved.  This
    keeps each session's score order but offers every session's best
    candidate before any session's second one.

    The items are ``(score, window, turn)`` triples; anything shorter or
    without a turn file is its own group.  The output is a permutation.
    """
    groups, order = {}, []
    for i, item in enumerate(scored or []):
        turn = item[2] if isinstance(item, (tuple, list)) and len(item) > 2 \
            else None
        key = str((turn or {}).get("file") or "?%d" % i) \
            if isinstance(turn, dict) else "?%d" % i
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    out = []
    depth = 0
    while len(out) < len(scored or []):
        for key in order:
            if depth < len(groups[key]):
                out.append(groups[key][depth])
        depth += 1
    return out


def _session_rank(turns):
    """[(file, rank, turn)] one best (earliest-ranked) turn per session."""
    best = {}
    for turn in turns or []:
        f = str((turn or {}).get("file") or "")
        if not f:
            continue
        rank = int((turn or {}).get("rank") or 0)
        if f not in best or rank < best[f][0]:
            best[f] = (rank, turn)
    return [(f, rank, turn) for f, (rank, turn) in sorted(
        best.items(), key=lambda kv: (kv[1][0], kv[0]))]


def pack_evidence(spans, turns, span, limit=MAX_SESSIONS,
                  max_bytes=MAX_BYTES):
    """The evidence package for one answer: cited span(s), then sessions.

    ``spans`` are the retrieved spans (``SpanHit`` keeps the organ hit, so
    the citation layer can resolve them), ``turns`` the parsed turns and
    ``span`` the answer's own span.  The answer's span is kept first and
    untouched; every other retrieved session contributes at most one span,
    in retrieval-rank order, until the session or byte bound is reached.

    Returns the original ``span`` unchanged when there is nothing to add,
    so a single-session answer keeps exactly its old result.
    """
    if not turns:
        return span
    by_file = {}
    for s in spans or []:
        try:
            name = str(s[1])
        except (TypeError, IndexError):
            continue
        if name and name not in by_file:
            by_file[name] = s
    primary = []
    if isinstance(span, tuple) and len(span) >= 2 and span[0]:
        primary.append(span)
    elif isinstance(span, list):
        primary.extend(x for x in span
                       if isinstance(x, tuple) and len(x) >= 2 and x[0])
    got = [str(x[1]) for x in primary if x[1]]
    out = list(primary)
    used = sum(len(str(x[0])) for x in out)
    for name, _rank, _turn in _session_rank(turns):
        if len(out) >= int(limit) or used >= int(max_bytes):
            break
        if name in got:
            continue
        hit = by_file.get(name)
        if hit is None:
            continue
        cost = len(str(hit[0]))
        if out and used + cost > int(max_bytes):
            continue
        got.append(name)
        out.append(hit)
        used += cost
    if len(out) <= len(primary):
        return span
    return out


def pack_from_package(span, pkg, ctx, limit=MAX_SESSIONS,
                      max_bytes=MAX_BYTES):
    """The evidence package of an answer that came from a retrieval package.

    Same contract as :func:`pack_evidence`, with the context package as the
    session inventory: the answer's own span stays first and untouched, and
    every other retrieved session contributes one exact organ span (the
    package already holds doc_id/version/offsets, so the citation layer can
    resolve it).  A branch that answered from the archive without naming a
    span (an aggregate, a ledger) gets the package's sessions as its
    evidence instead of nothing.

    Returns ``span`` unchanged when there is nothing to add.
    """
    if not isinstance(pkg, dict) or not isinstance(ctx, dict):
        return span
    evidence = [e for e in (pkg.get("evidence") or []) if isinstance(e, dict)]
    if not evidence:
        return span
    filemap = ctx.get("rust_filemap") or {}
    dates = ctx.get("rust_doc_dates") or {}
    primary = []
    if isinstance(span, tuple) and len(span) >= 2 and span[0]:
        primary.append(span)
    elif isinstance(span, list):
        primary.extend(x for x in span
                       if isinstance(x, tuple) and len(x) >= 2 and x[0])
    got = {str(x[1]) for x in primary if x[1]}
    out = list(primary)
    used = sum(len(str(x[0])) for x in out)
    added = 0
    for ev in evidence:
        if added >= int(limit) or used >= int(max_bytes):
            break
        name = str(filemap.get(ev.get("doc_id"), ev.get("doc_id") or ""))
        if not name or name in got:
            continue
        text = ev.get("excerpt") or ""
        cost = len(text)
        if out and used + cost > int(max_bytes):
            continue
        header = "### %s (text)" % name
        date = dates.get(ev.get("doc_id"))
        if date:
            header += " [session: %s]" % date
        hit = {"doc_id": ev.get("doc_id"), "version": ev.get("version"),
               "start": ev.get("start"), "end": ev.get("end"),
               "section": ev.get("section") or "", "text": text}
        try:
            from .span_hit import SpanHit
        except ImportError:
            from span_hit import SpanHit
        out.append(SpanHit(header + "\n" + text, name, hit))
        got.add(name)
        used += cost
        added += 1
    if not added:
        return span
    return out
