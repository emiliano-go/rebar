"""Fusion of organ context into the decoder's constrained decode.

The organ computes values, evidence and state before the decoder runs
(`organ/fused_context.py`). This module narrows the decoder's grammar with
that context and records what the decode did with it:

    grammar  the constrained-decode templates are expanded with the values the
             organ already computed and verified, so a slot the context knows
             is not re-guessed byte by byte.
    trace    after the decode, the proposal is checked against the fused
             fields and the verdict is recorded for the turn trace.

    REBAR_FUSION only selects *extra* modes. The proven core, ``DEFAULT_MODES``
    (grammar and trace), is mandatory and always on: unset or empty is the
    core, off/none/0/false is the core too, and ``-grammar`` cannot remove it.
    Otherwise a comma (or semicolon) list: ``all`` (or 1, on, true, yes) turns
    every mode on, ``default`` names the core, an optional ``name`` adds one,
    and an unknown word adds nothing.

Every function degrades to the baseline: a context with nothing to fuse
returns what the caller had, never an exception. The decode bytes are
therefore the baseline bytes whenever fusion cannot run, which is the
deterministic fallback.
"""
from __future__ import annotations

import contextvars
import os
import re

ENV = "REBAR_FUSION"

MODES = ("grammar", "trace")

#: The mandatory core: the two modes that cannot lose bytes. ``grammar`` only
#: ever adds template alternatives (``strict`` defaults on, so the baseline
#: language stays a subset), and ``trace`` records the verdict without
#: touching the decode. They are always in ``modes()`` whatever the env says.
#: See docs/architecture/fusion-defaults.md.
DEFAULT_MODES = ("grammar", "trace")

_SLOT_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")

#: The trace of the current decode. A ContextVar, not a module global: the
#: server decodes several sessions in one process (threads and tasks share the
#: module), and a global would hand one turn's verdict to the next - the
#: fallback trace of another session would read as this turn's.
_LAST = contextvars.ContextVar("rebar_fusion_trace", default=None)


def begin():
    """Start a fresh decode's trace: no earlier turn's verdict is readable.

    A decode that fuses nothing must report nothing, not the last fused
    decode's note. Called by the decoder entry points, and cheap enough that
    a caller may call it per decode.
    """
    _LAST.set(None)


def modes():
    """The fusion modes this process enables (parsed per call; env is live).

    ``DEFAULT_MODES`` is the mandatory core and is always included. The env
    var can only add the optional modes: an off value or ``-name`` that names
    a core mode is a no-op, so fusion cannot be disabled from the outside.
    """
    raw = os.environ.get(ENV)
    if raw is None or not raw.strip():
        return frozenset(DEFAULT_MODES)
    low = raw.strip().lower()
    if low in ("0", "off", "none", "false"):
        return frozenset(DEFAULT_MODES)
    out = set()
    for part in raw.replace(";", ",").split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in ("1", "on", "all", "true", "yes"):
            out.update(MODES)
        elif p == "default":
            out.update(DEFAULT_MODES)
        elif p in MODES:
            out.add(p)
        elif p.startswith("-") and p[1:] in MODES:
            out.discard(p[1:])
    return frozenset(out | set(DEFAULT_MODES))


def on(mode):
    return mode in modes()


def enabled():
    return bool(modes())


# ----------------------------------------------------------------- grammar
STRICT_ENV = "REBAR_FUSION_STRICT"


def strict():
    """Whether a fused slot is narrowed to the organ's grounded values.

    Narrowing is the point of conditioning: the organ already computed the
    value, so re-guessing it is what fusion removes. Only grounded values are
    offered (``fused_context.FusedField.grounded``), so a narrowed slot admits
    what the evidence says rather than a guess: the C1 rule from the fusion
    research, where hard value slots reached .792 memory EM with zero
    fabricated values against .000 for context injection. The untouched
    template is kept whenever narrowing produced nothing.
    ``REBAR_FUSION_STRICT=0`` opts out.
    """
    raw = os.environ.get(STRICT_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no")


def value_templates(templates, ctx, cap=64):
    """Templates expanded with the fused values each slot may take.

    With ``REBAR_FUSION_STRICT=0`` the generic form of a narrowed template is
    kept too; the untouched template is kept whenever narrowing produced
    nothing or the expansion hit ``cap``. Expansion is bounded and
    deterministic.
    """
    base = list(templates or ())
    if not on("grammar") or not ctx or not base:
        return base
    cap = int(cap)
    if cap <= 0:
        return base
    narrow = strict()
    out, seen = [], set()
    for tmpl in base:
        variants = [tmpl]
        for slot in _SLOT_RE.findall(tmpl):
            values = ctx.value_for(slot)[:4]
            if not values:
                continue
            grown = []
            for partial in variants:
                for value in values:
                    grown.append(partial.replace("{%s}" % slot, value, 1))
            variants = grown[:cap]
        if narrow and variants != [tmpl]:
            variants = [v for v in variants if v != tmpl]
        elif not narrow and tmpl not in variants:
            variants.insert(0, tmpl)
        for variant in variants:
            if variant in seen:
                continue
            seen.add(variant)
            out.append(variant)
            if len(out) >= cap:
                return out or base
    return out or base


# ------------------------------------------------------------------- trace
def _fold(text):
    return " ".join(str(text or "").lower().split())


def note_proposal(proposal, ctx):
    """Record how the proposal relates to the fused fields (turn trace)."""
    if not ctx or not on("trace"):
        return None
    prop = _fold(proposal)
    matched, missed = [], []
    for f in ctx.fields:
        if f.kind == "state":
            continue
        value = _fold(f.value)
        if value and value in prop:
            matched.append(f.source_id)
        else:
            missed.append(f.source_id)
    note = {
        "fused": True,
        "fields": len(ctx.fields),
        "matched": matched,
        "missed": missed,
        "fingerprint": ctx.fingerprint(),
        "modes": tuple(sorted(modes())),
    }
    _LAST.set(note)
    return note


def note_fallback(reason, ctx=None):
    """Record that the fused arm ran the baseline instead, and why."""
    if not on("trace"):
        return None
    note = {
        "fused": False,
        "reason": str(reason or ""),
        "fingerprint": ctx.fingerprint() if ctx else "",
        "modes": tuple(sorted(modes())),
    }
    _LAST.set(note)
    return note


def last_trace():
    """The last fused-decode verdict, or None before any decode."""
    note = _LAST.get()
    return dict(note) if note else None
