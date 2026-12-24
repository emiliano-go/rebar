# ruff: noqa: F401,F405  # star re-exports consumer names
"""E1c: typed extraction for consumer questions, measured on the shared consumer
corpus in bench_data.py (formerly consumer_bench.py). v5.

v4 held-out lesson (consumer_fresh.py, second archive, prototype untouched): 2/10 ok, 0 wrong,
8 safe gaps. The gaps decompose into four measured classes:
- the ANCHOR TABLE was corpus-1 knowledge ('flight', 'insurance', 'book club' were absent), so
  v5 derives the anchor from the QUESTION's own subject words via 5-byte stem prefixes
  (delivery -> deliv, matching 'deliver' and 'delivery') instead of a lookup table;
- question-document vocabulary differs ('appointment' vs 'check-up', 'meeting' vs 'meets');
  the stem-prefix anchor plus OR over subject words covers the surviving cases;
- the ROUTER keywords were too narrow ('cost', 'spend...total', 'which file talks about');
- the verify CLAIM SHAPE was hardcoded to 'the warranty covers'; v5 splits generic claims
  after ':' and checks each verbatim against the retrieved text.

Other v5 changes, each fixing a measured corpus-2 gap:
- date and conflict are ONE type: dates are gathered across all anchor-matching documents, one
  value -> answer, several -> conflict report (a moved flight is a conflict, not a top-span pick);
- closest(): each anchor match contributes its NEAREST date only - a document mentioning
  'runs out on X, decision by Y' answers X, not a conflict between X and Y;
- money/sum anchor on the FULL text (headers included): the topic word can live in the header
  ('pharmacy note') while the fact lives in the body; dates stay body-only (header dates are
  note-timestamps, not facts);
- expire falls back to a stated expiry ('expires on 22/08/27') when no start+duration exists.

Protocol: corpus-1 must stay 9/9 (regression); corpus-2 is the set the fixes were designed
AFTER, so it measures fix-of-known-gaps; a third archive (consumer_third.py) is the
generalization check - authored with knowledge of the machinery, so it validates consistency
and content transfer, not phrasing independence.
"""

import os
import re
import sys


def _note(name, **fields):
    """Record an optional component's activation; never raise."""
    try:
        from ..component_trace import note
    except ImportError:
        try:
            from component_trace import note
        except ImportError:
            return
    note(name, **fields)

try:
    from .consumer_answer import (TYPO_Q, _answer_date, _answer_diff,
                                 _answer_diagram, _answer_doc, _answer_expire,
                                 _answer_ident, _answer_list, _answer_money,
                                 _answer_count, _answer_name, _answer_sum,
                                 _answer_verify,
                                 _answer_whatis, preference_answer, q_list,
                                 resolve_bare_number, _creation_day_answer,
                                 _who_early_answer)
    from .consumer_arch import *  # noqa: F401,F403,F405
    from .consumer_arch import _mmd_label, diagram_answer  # noqa: F401
    from .consumer_text import *  # noqa: F401,F403,F405
    from .consumer_process import process_answer
    from .consumer_span import minimal_span
    from .consumer_memory import memory_span
    from .consumer_episodic import answer_episodic
    from .consumer_plan_exec import plan_answer
except ImportError:  # loaded flat (script/test path inserts)
    from consumer_answer import (TYPO_Q, _answer_date, _answer_diff,
                                 _answer_diagram, _answer_doc, _answer_expire,
                                 _answer_ident, _answer_list, _answer_money,
                                 _answer_count, _answer_name, _answer_sum,
                                 _answer_verify,
                                 _answer_whatis, preference_answer,
                                 resolve_bare_number, _creation_day_answer,
                                 _who_early_answer)
    from consumer_arch import *  # noqa: F401,F403,F405
    from consumer_arch import _mmd_label, diagram_answer  # noqa: F401
    from consumer_text import *  # noqa: F401,F403,F405
    from consumer_process import process_answer
    from consumer_span import minimal_span
    from consumer_memory import memory_span
    from consumer_episodic import answer_episodic
    from consumer_plan_exec import plan_answer

try:
    from core_py.answer_render import canonical_result
    from core_py.answer_semantics import realize
except ImportError:  # a flat checkout that put the consumer dir on the path
    from answer_render import canonical_result
    from answer_semantics import realize

try:
    from .. import latent_context as _latent
except ImportError:  # flat import path
    try:
        from organ import latent_context as _latent
    except ImportError:
        _latent = None

_QUOTED_RE = re.compile(r"[\"“]([^\"”]{2,60})[\"”]")
_CAP_RUN_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*(?:\s+(?:[A-Z][A-Za-z0-9]*|\d+(?:/\d+)?|of|the|de|van|von))*\b")
_OR_RE = re.compile(r"\bor\b")
_ALNUM_RE = re.compile(r"[A-Za-z0-9']+")
_YMD_RE = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")
_DMY_RE = re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b")
_HM_RE = re.compile(r"(\d{1,2}):(\d{2})")
_FIRST_RE = re.compile(r"\b(first|earliest|earlier|oldest)\b")
_ROLE_HEAD_RE = re.compile(r"(?m)^(?:User|Assistant|Human|System)\s*:\s")
_IDENT_FOLD_RE = re.compile(r"\b([A-Z])[\s\-\.]{1,2}(\d{1,4})\b")
# A "sealed record for sector X" question names a sealed needle by its exact
# sector identifier (an uppercase word + a hyphenated number, e.g. "KESTREL-1500").
# The answer is the one record whose sector matches byte for byte; a sector the
# archive does not hold is an abstention, never the nearest other sector's code.
_SEALED_RECORD_RE = re.compile(
    r"\bsealed\s+record\b[^.?!]{0,80}?\bsector\s+([A-Z][A-Z0-9]{0,24}-[0-9]{2,})\b",
    re.IGNORECASE)


def _choice_candidates(q):
    out, seen = [], set()
    for m in _QUOTED_RE.finditer(q):
        c = m.group(1).strip()
        if c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    _skip = {"which", "what", "when", "where", "who", "how", "first",
             "last", "earliest", "latest", "earlier", "later", "the",
             "i", "a", "an", "it", "its", "this", "that", "did", "got"}
    for m in _CAP_RUN_RE.finditer(q):
        c = m.group(0).strip()
        if c.lower() in seen or c.lower() in _skip or len(c) < 2:
            continue
        seen.add(c.lower())
        out.append(c)
    if len(out) < 2:
        # Lowercase alternatives ("the bike or the car?"): each side of
        # an "or" contributes its last content-word run as a candidate.
        _qstop = _skip | {"me", "my", "you", "your", "take", "care",
                          "took", "had", "have", "was", "were", "did",
                          "does", "done", "make", "made", "get", "got"}
        for part in _OR_RE.split(q):
            toks = [w for w in _ALNUM_RE.findall(part)
                    if w.lower() not in _qstop]
            if not toks:
                continue
            c = toks[-1].strip(".,?")
            if len(c) >= 3 and c.lower() not in seen and c.lower() not in _skip:
                seen.add(c.lower())
                out.append(c)
    return out


def _section_date(tx):
    for ln in tx.split("\n")[:3]:
        ymd = None
        m = _YMD_RE.search(ln)
        if m:
            ymd = tuple(int(x) for x in m.groups())
        else:
            m2 = _DMY_RE.search(ln)
            if m2:
                a, b, y = (int(x) for x in m2.groups())
                if y < 100:
                    y += 2000
                ymd = (y, a, b)
        if ymd:
            tm = _HM_RE.search(ln)
            hm = (int(tm.group(1)), int(tm.group(2))) if tm else (0, 0)
            return ymd + hm
    return None


def _answer_choice(q, ctx, depth, stems, spans):
    cands = _choice_candidates(q)
    if len(cands) < 2:
        return ("abstain", "no dated candidates named in the question", None)
    doc = ctx["doc"]
    if isinstance(doc, (bytes, bytearray)) or hasattr(doc, "decode"):
        doc = doc.decode("latin-1")
    want_first = bool(_FIRST_RE.search(q.lower()))
    dated = []
    for c in cands:
        ds = []
        for s0, s1, _hdr in ctx["spans"]:
            tx = doc[s0:s1]
            _at = tx.lower().find(c.lower())
            if _at >= 0:
                d0 = _section_date(tx)
                if d0:
                    ds.append((d0, s0 + _at))
        if not ds:
            return ("abstain", "no dated mention of %s in the archive" % c, None)
        dated.append(((min(ds) if want_first else max(ds)), c))
    dated.sort(key=lambda x: x[0])
    pick = dated[0] if want_first else dated[-1]
    other = dated[1] if want_first else dated[-2]
    if pick[0] == other[0]:
        return ("conflict", "both named on the same date: %s" % pick[1], spans[:1])
    return ("answer", pick[1], spans[:1])


def _subject_names(q, stems):
    """The question's own words for these stems, in the question's order.

    The abstain notes are read by the person who asked, and a stem is an
    internal 5-character prefix: "what is a quokka" was refused with
    "subject not in archive: quokk". Matching still runs on stems (that is
    the design); only the message goes back to the words that were typed.
    """
    names = {}
    for w in subject_words(q):
        names.setdefault(token_stem(w), w)
    return [names.get(s, s) for s in sorted(stems)]


def _conversational(ctx):
    """The archive is a dated conversation (role-prefixed turns), not a
    document corpus: personal-memory reading is the right first reader."""
    doc = ctx.get("doc")
    if doc is None:
        return False
    try:
        head = doc[:6000] if isinstance(doc, str) else bytes(doc[:6000]).decode(
            "latin-1", "replace")
    except Exception:
        return False
    return bool(_ROLE_HEAD_RE.search(str(head)))


_NUM_IN_TEXT = re.compile(r"\d[\d,.]*")


def _event_checked(q, ctx, result):
    """Replace an answer the Rust event store proves outdated or missing.

    The event organ keeps every dated claim and its supersession, so it can
    see what a single retrieved span cannot: that the answer repeats a value
    the person later changed, or that a count/sum question was answered
    without a number. It is an override only under a high-confidence
    verdict; an absent organ, an error or an `ok` verdict leaves the answer
    untouched. The replacement carries the event's own provenance span, so a
    corrected answer is still citable.
    """
    if not isinstance(result, tuple) or not result:
        return result
    status = result[0]
    if status not in ("answer", "conflict"):
        return result
    rust = (ctx or {}).get("rust")
    if rust is None or not hasattr(rust, "events"):
        return result
    value = str(result[1]) if len(result) > 1 else ""
    if not value:
        return result
    try:
        rep = rust.events("check", q, answer=value)
    except Exception:
        return result
    if not isinstance(rep, dict):
        return result
    check = rep.get("check") or {}
    better = check.get("better") or {}
    if not isinstance(better, dict) or not better:
        return result
    kind = str(better.get("kind") or "")
    new = str(better.get("value") or "").strip()
    if not new or new.lower() == value.lower():
        return result
    conf = float(better.get("confidence") or 0.0)
    if kind == "latest":
        if conf < 0.7:
            return result
    elif kind in ("count", "sum", "diff", "avg"):
        # Filling a hole is safer than overriding a stated number: only when
        # the answer carries no number of its own.
        if conf < 0.6 or _NUM_IN_TEXT.search(value):
            return result
    else:
        return result
    ref = (check.get("refs") or [{}])[0]
    doc = ref.get("doc_id") if isinstance(ref, dict) else ""
    if not doc and len(result) > 2 and isinstance(result[2], tuple) \
            and len(result[2]) > 1:
        doc = result[2][1]
    return canonical_result((status, new, (new, doc or "")))


def _abstain_organ():
    """The frozen veto organ, or None when it is not deployed here.

    Imported lazily: a deployment without the organ must answer exactly as
    before, and the flat import path (``consumer_extract`` as a top-level
    module) has no package to resolve a relative import through.
    """
    try:
        from .. import abstain_organ as organ
    except ImportError:
        try:
            from organ import abstain_organ as organ
        except ImportError:
            return None
    return organ if organ.enabled() else None


def _abstain_evidence(ctx, span, limit=16000):
    """The text a veto may read: the cited span(s) plus the retrieved spans.

    Only material this turn already holds - no lookup, no re-retrieval.  The
    cited span comes first so a cap never drops it.
    """
    parts = []
    if isinstance(span, tuple) and span:
        parts.append(str(span[0]))
    elif isinstance(span, list):
        for item in span:
            if isinstance(item, tuple) and item:
                parts.append(str(item[0]))
            elif isinstance(item, str):
                parts.append(item)
    elif isinstance(span, str):
        parts.append(span)
    doc = (ctx or {}).get("doc")
    for start, end, _hdr in ((ctx or {}).get("spans") or [])[:4]:
        if doc is None:
            break
        try:
            chunk = doc[start:end]
            if isinstance(chunk, (bytes, bytearray)):
                chunk = chunk.decode("latin-1")
            parts.append(str(chunk))
        except Exception:
            break
    out, total = [], 0
    for text in parts:
        if not text or text in out or total >= limit:
            continue
        text = text[:limit - total]
        out.append(text)
        total += len(text)
    return out


def _abstain_archive_has(ctx):
    """A per-word predicate over the archive, or None when it cannot answer.

    ``has_terms`` is the organ's own attestation op; None (an old binary, a
    failed call) is returned to the caller as "cannot say", which the organ
    never reads as absence.
    """
    rust = (ctx or {}).get("rust")
    if rust is None or not hasattr(rust, "has_terms"):
        return None

    def probe(word):
        try:
            got = rust.has_terms(word)
        except Exception:
            return None
        return got if isinstance(got, bool) else None

    return probe


def _abstain_checked(q, ctx, result):
    """Offer an answer to the frozen veto organ; return it or an abstention.

    The organ is separate from the producer: it cannot change the answer
    text, only withhold it.  A veto becomes an ordinary abstention with the
    organ's calibrated reason, so every downstream consumer keeps its
    existing refusal path.
    """
    organ = _abstain_organ()
    if organ is None or not isinstance(result, tuple) or len(result) < 2:
        return result
    status, value = result[0], str(result[1] or "")
    if status not in ("answer", "conflict") or not value.strip():
        return result
    span = result[2] if len(result) > 2 else None
    evidence = _abstain_evidence(ctx, span)
    decision = organ.decide_answer(q, value, evidence,
                                   archive_has=_abstain_archive_has(ctx))
    organ.debug_dump("answer", {"q": q, "answer": value, "status": status,
                                "decision": decision.trace()})
    if decision.veto:
        _note("abstain_organ", veto=True, reason=str(decision.reason)[:120])
        return ("abstain", "abstention organ: %s" % decision.reason, None)
    _note("abstain_organ", veto=False)
    return result


def answer(q, L, ctx, depth=False):
    """The consumer's answer, specialised handler first, episodic path after.

    The handlers below were written for prose archives and each owns one
    question shape. A conversational archive asks shapes nobody wrote a
    handler for, and the specialist then abstains for a reason that is
    about its own vocabulary ("subject combination not on record"), not
    about the archive. So every abstention is offered to the general
    episodic path (consumer_episodic), which reads the retrieved turns and
    extracts the answer shape the question asks for. An episodic answer is
    only taken when it actually produced one; the specialist's named
    abstention is kept otherwise, so a refusal still says why.
    """
    base = canonical_result(_answer(q, L, ctx, depth))
    if isinstance(ctx, dict) and ctx.pop("_structured_qa_result", None) is not None:
        return base
    base = _chain_override(q, ctx, base)
    # the rules answer, before any optional neural arm may change it: the
    # calibration gate below decides whether a change is kept. The
    # deterministic surface realization belongs to the rules answer - it is
    # not a neural arm - so it is applied before the snapshot; otherwise the
    # gate compares the realized output with the unrealized rules and
    # reverts a surface repair ("four" -> "4", "Paris with my family" ->
    # "Paris") as if a model had changed the value.
    _rules = _realized(q, base)
    # Multi-view generation (opt-in, REBAR_MULTIVIEW=1): the same evidence
    # package is read by several independent views, their values are pooled
    # and verified, and one is selected under a demand-typed gate.  It is a
    # supply stage before abstention/control/realization, never a replacement
    # for them; off or failing returns the base answer unchanged.
    try:
        try:
            from . import multiview as _mv
        except ImportError:  # flat import path (the server imports this module
            import multiview as _mv  # as a top-level module)
        _before = base
        base = _mv.maybe_answer(q, L, ctx, base, depth=depth)
        _note("multiview", changed=base != _before)
    except Exception:
        pass
    res = _abstain_checked(q, ctx, _event_checked(q, ctx, base))
    out = _pcg_shadow(q, _controlled(q, L, ctx, _realized(q, res)))
    return _neural_gate(_rules, out, ctx)


def _chain_override(q, ctx, result):
    """Follow a relation chain over the whole archive before settling.

    A multi-hop question ("the spouse of the author of X") is answered by the
    ordinary reader from one retrieved sentence - the first hop - because a
    single span establishes one relation. The chain resolver walks the hops
    over the archive text, always taking the latest statement of a relation,
    and its value replaces the answer only when every hop resolved and the
    value reads like an entity. On a question without a chain it does nothing.
    """
    if not isinstance(ctx, dict):
        return result
    try:
        from . import relation_chain as _rc
    except ImportError:
        import relation_chain as _rc
    if not _rc.enabled():
        return result
    # The chain walk is O(document): it decodes the whole archive and scans
    # every statement for each hop. A sealed-record lookup is an exact needle
    # read, never a relation chain, so skip the whole-document decode for it.
    # Do not skip other shapes on a single segmenter predicate: possessive
    # multi-hop questions ("Vega's launch window") are resolved by the chain
    # even though they have no explicit "of" segment.
    if _SEALED_RECORD_RE.search(q or ""):
        return result
    doc = ctx.get("doc")
    if doc is not None:
        # The whole archive, not the retrieved window: a chain hop must see a
        # later statement even when retrieval did not rank it.
        text = (doc.decode("latin-1") if hasattr(doc, "decode")
                else str(doc))
        spans = [text]
    else:
        try:
            from .consumer_aggregate import archive_spans as _archive_spans
        except ImportError:
            from consumer_aggregate import archive_spans as _archive_spans
        spans = _archive_spans(ctx)
        if not spans:
            return result
        text = "\n".join(str(t) for t, _f in spans)
    got = _rc.chain_answer_with_source(q, text)
    if os.environ.get("REBAR_CHAIN_DEBUG"):
        sys.stderr.write("chain: spans=%d text=%d got=%r\n"
                         % (len(spans), len(text), got))
    if not got or not _rc.entity_like(got[0]):
        return result
    _note("relation_chain", value=str(got[0])[:80])
    return ("answer", got[0], (got[1], ""))


def _realized(q, result):
    """The answer in the shape the question asked for.

    The surface step before the controller: ``answer_semantics.realize``
    only chooses among the value's own forms (currency symbol and grouping,
    the asked unit when the conversion is exact, the typed span of a
    paragraph, a place without its introducing clause).  It never invents a
    value, and any failure returns the answer unchanged.  Set
    REBAR_ANSWER_REALIZE=0 to compare against the un-realised surface.
    """
    if os.environ.get("REBAR_ANSWER_REALIZE", "1") == "0":
        return result
    try:
        if not isinstance(result, tuple) or len(result) < 2 \
                or result[0] != "answer":
            return result
        value = result[1]
        if not isinstance(value, str) or "```" in value:
            return result
        new = realize(value, q)
        if new and new != value:
            return (result[0], new) + tuple(result[2:])
    except Exception:
        return result
    return result


def _controlled(q, L, ctx, res):
    """The verified step controller's check of a consumer answer (opt-in).

    A separate stage after the answer is produced: it records the answer in a
    typed ledger, checks it against the evidence with the verifier bus, and
    can apply one deterministic repair or refuse.  When the answer is a
    refusal and the retry reading is enabled, it may spend one more bounded
    step on an alternate reading of the question.  Off unless
    REBAR_STEP_CONTROLLER=1 (or REBAR_VERIFIER=1), and it never breaks the
    answer path - any failure returns the answer unchanged.
    """
    try:
        from . import step_controller as _C
    except ImportError:
        import step_controller as _C
    try:
        retry = None
        if res[0] != "answer":
            retry = lambda: _retry_reading(q, L, ctx)
        out = _C.control_answer(q, ctx, res, retry=retry)
        _note("step_controller", changed=out != res)
        return out
    except Exception:
        return res


def _pcg_shadow(q, result):
    """Run the pointer-copy generative head beside the answer, or apply it.

    Opt-in (REBAR_PCG_SHADOW=1). The head realizes a verified span into a
    grounded sentence; in shadow mode (the default) its output is recorded on
    the component trace and the deterministic answer is kept, because
    replacing every extractive answer with generated text is a different
    system. REBAR_PCG_APPLY=1 applies the realization when the head returns
    one.
    """
    if os.environ.get("REBAR_PCG_SHADOW", "0") != "1":
        return result
    if not isinstance(result, tuple) or len(result) < 2 \
            or result[0] != "answer":
        return result
    try:
        try:
            from ..pointer_copy_runtime import (pointer_copy_status,
                                                realize_with_pointer_copy)
        except ImportError:
            from pointer_copy_runtime import (pointer_copy_status,
                                              realize_with_pointer_copy)
        status = pointer_copy_status()
        if not status.get("ready"):
            _note("pcg", outcome="unavailable",
                  why=str(status.get("backend") or "not ready")[:80])
            return result
        span = result[2] if len(result) > 2 else None
        text = (span[0] if isinstance(span, tuple) and span
                else str(span or ""))
        got = realize_with_pointer_copy(str(q), str(result[1]), str(text))
        _note("pcg", outcome="ran" if got else "none",
              realized=str(got)[:160] if got else "")
        if got and os.environ.get("REBAR_PCG_APPLY", "0") == "1":
            # the head's template is not part of the answer: apply its slot
            return (result[0], _strip_realization(got)) + tuple(result[2:])
        return result
    except Exception as e:
        _note("pcg", outcome="error", error=str(e)[:200])
        return result


def _strip_realization(text):
    try:
        from .neural_gate import strip_realization
    except ImportError:
        from neural_gate import strip_realization
    return strip_realization(text)


def _neural_gate(base, final, ctx=None):
    """Keep a neural answer change only when the calibration gate supports it.

    The rules answer is the fallback, so a change the gate rejects can only
    restore what the deterministic path said. With the default ``agree`` mode
    a change is kept only when it is a surface repair of the same value, or a
    grounded fill of an abstention - never a semantically different value on
    the strength of an uncalibrated head.
    """
    try:
        from . import neural_gate as G
    except ImportError:
        import neural_gate as G
    if not G.enabled() or not isinstance(final, tuple) or len(final) < 2 \
            or not isinstance(base, tuple) or len(base) < 2:
        return final
    span = final[2] if len(final) > 2 else (base[2] if len(base) > 2 else None)
    span_text = str(span[0]) if isinstance(span, tuple) and span else ""
    keep, why = G.decide(base[1], final[1], span_text=span_text,
                         base_abstained=(base[0] != "answer"))
    _note("neural_gate", keep=keep, reason=why)
    return final if keep else base


_RETRY_FILL = re.compile(
    r"\b(?:i|me|my|mine|we|our|you|your|the|a|an|do|does|did|have|has|had"
    r"|was|were|is|are|am|remember|that|please)\b", re.I)


def _retry_query(q):
    """A content-word reading of the question for one bounded retry.

    It is a different call key (the fillers are gone), so the planner treats
    it as a new step, and it is a paraphrase of the same goal, so the ledger
    dedupes it when it returns the same answer.
    """
    rq = _RETRY_FILL.sub(" ", q or "")
    rq = " ".join(rq.split()).strip(" ?.!")
    return rq if len(rq.split()) >= 2 else ""


def _retry_reading(q, L, ctx):
    """One alternate reading of a refused question, or None.

    The plan path is tried first (it decomposes), then the episodic reader.
    This is not a generator: both are existing consumers of the same
    archive, and the controller only selects their answer if the verifier
    bus accepts it.
    """
    rq = _retry_query(q)
    if not rq or rq == q:
        return None
    try:
        r = plan_answer(rq, L, ctx)[0]
    except Exception:
        r = None
    if r is not None and r[0] == "answer":
        return r
    try:
        ep = answer_episodic(rq, L, ctx)
    except Exception:
        ep = None
    if ep is not None and ep[0] == "answer":
        return ep
    return None


def _answer(q, L, ctx, depth=False):
    """Answer one question, then keep the whole retrieved evidence package.

    The reader decides on one span (or on no span at all); the package it
    decided over is the evidence for that decision.  Packing it here, once,
    covers every branch - prose, episodic, preference, plan - instead of
    only the one that happens to return a span.
    """
    # The selection stage reads the turns of THIS call only: a stale stash
    # from an earlier call in the same context is not evidence for this one.
    if isinstance(ctx, dict):
        ctx.pop("_answer_turns", None)
        # the extracted view's evidence is this call's, never the previous
        # question's: a short-circuited path must not hand stale spans on.
        ctx.pop("_prose_spans", None)
    result = _answer_impl(q, L, ctx, depth)
    try:
        from . import coverage_first as _cf
    except ImportError:
        import coverage_first as _cf
    if (_cf.enabled("evidence") and result[0] == "answer"
            and not isinstance(result[2], list) and isinstance(ctx, dict)):
        pkg = ctx.get("_context_package")
        result = (result[0], result[1],
                  _cf.pack_from_package(result[2], pkg, ctx))
    return _select(q, ctx, result)


def _select(q, ctx, result):
    """Collect answer candidates and, when on, choose among them.

    A diagnostic by default: ``REBAR_ANSWER_ARB=shadow`` records what the
    ledger, the whole-archive aggregate and a typed plan would have said
    beside the answer the routing produced, and changes nothing.
    ``REBAR_ANSWER_ARB=on`` additionally applies answer_select.choose.
    """
    try:
        from . import answer_select as _as
    except ImportError:
        import answer_select as _as
    if not _as.enabled() or not isinstance(ctx, dict):
        return result
    if not isinstance(result, tuple) or len(result) < 2:
        return result
    # Only a turn that actually read retrieved evidence is a question: the
    # "remember that ..." calls of ingestion also run through this path, and
    # they have no turns, no candidates and no reason to pay for the stage.
    turns = ctx.pop("_answer_turns", None) or []
    if not turns or not _as.is_question(q):
        return result
    primary = result[1] if result[0] in ("answer", "conflict") else None
    span = result[2] if len(result) > 2 else None
    cands = _as.collect(q, ctx, turns, primary=primary,
                        primary_detail={"date": _span_date(ctx, span)})
    # choose() arbitrates candidates against a primary answer; with no
    # primary (the reader abstained) there is nothing to arbitrate against,
    # and treating the first mechanism candidate as if it were the primary
    # lets a weaker arm (rust count, etc.) win an abstention.  Only the
    # explicit state fill below may answer an empty turn.
    chosen = (_as.choose(q, cands)
              if _as.mode() == "on" and primary is not None else None)
    if (chosen is None and primary is None and _as.mode() == "on"):
        # The reader abstained: a typed state candidate is the archive's own
        # statement of the asked value and may answer in its place.  Only
        # the state arm fills an empty turn; the other mechanisms keep
        # their existing conservative role.
        strong = [c for c in cands if c.source == "state"
                  and c.detail.get("kind") == "state"
                  and c.detail.get("cued")
                  and not re.search(r"\bhow often\b", q or "", re.I)
                  and float(c.detail.get("score") or 0) >= 2.0]
        if strong:
            chosen = strong[0] if len(strong) == 1 else _as.arbitrate(
                q, strong)
    _as.record(q, cands, chosen)
    _note("selector", mode=_as.mode(), candidates=len(cands),
          chosen=bool(chosen))
    # A primary whose surface kind cannot answer the asked kind is not an
    # answer.  Under ``on`` the selection refuses it (the conservative
    # no-answer behaviour of the QA gate) instead of emitting a wrong-shaped
    # fragment such as "$5" for a "where" question.
    if (chosen is None and _as.mode() == "on" and primary
            and not _as.shape_ok(q, primary)):
        return ("abstain", "answer shape does not match the asked kind", span)
    if chosen is None:
        return result
    if primary is None:
        return ("answer", chosen.value, span)
    return (result[0], chosen.value, span)


def _span_date(ctx, span):
    """The ISO date of the first session a span cites, or None."""
    files = []
    if isinstance(span, tuple) and len(span) >= 2 and span[1]:
        files.append(str(span[1]))
    elif isinstance(span, list):
        for item in span:
            if isinstance(item, tuple) and len(item) >= 2 and item[1]:
                files.append(str(item[1]))
    filemap = (ctx or {}).get("rust_filemap") or {}
    dates = (ctx or {}).get("rust_doc_dates") or {}
    rev = {}
    for did, name in filemap.items():
        rev.setdefault(str(name), did)
    for name in files:
        did = rev.get(name)
        if did is None:
            continue
        m = re.search(r"(\d{4})/(\d{2})/(\d{2})", str(dates.get(did) or ""))
        if m:
            return "-".join(m.groups())
    return None


def _answer_impl(q, L, ctx, depth=False):
    """The routing body of :func:`answer`, before canonical rendering."""
    try:
        from . import coverage_trace as _ct
    except ImportError:
        import coverage_trace as _ct
    try:
        from . import coverage_first as _cf
    except ImportError:
        import coverage_first as _cf
    if isinstance(ctx, dict) and _cf.enabled("merge"):
        # one question, one working set: a search later in this turn must
        # not inherit a previous turn's packages
        ctx.pop("_pkg_history", None)
    absent = absent_code_symbol(q, ctx)
    if absent is not None:
        _ct.trace("route", q=q, branch="absent_code", status="abstain")
        return ("abstain", "no definition for %s in the archive" % absent, None)
    direct = _latent_direct(q, ctx)
    if direct is not None:
        return direct
    # A transcript-shaped archive is episodic by nature: its evidence is a
    # turn by a speaker, so the general path goes first and the prose
    # handlers remain the fallback. On a prose archive the order is the
    # reverse. The genre comes from ingestion, not from the file name.
    # A transcript-shaped archive is episodic whatever the question's shape:
    # the prose handlers were written for sections about a subject, and even
    # the shapes they own (a choice, a date) are answered from a turn here.
    # They still run as the fallback when the episodic path finds nothing.
    n_dialogue = (ctx or {}).get("dialogue_turns", 0)
    dialogue = n_dialogue >= 4
    _ct.trace("route", q=q, branch="start", dialogue=bool(dialogue),
              n_dialogue=n_dialogue)
    # A preference question is answered by synthesis over the whole
    # transcript, not by one retrieved turn: give the preference branch the
    # first word on ANY conversation archive, not only a long one. The
    # branch's own guards decide (advice shape, at least two user turns, a
    # profile worth composing from) and it returns None otherwise, so every
    # other shape keeps the order below unchanged. Length is not a reason to
    # withhold it: a three-turn chat that states a preference and then asks
    # for advice used to skip the branch and be answered by echoing a turn.
    if n_dialogue:
        pref = preference_answer(q, ctx, L)
        if pref is not None:
            _ct.trace("preference", q=q, status=pref[0], value=pref[1],
                      span_doc=_ct.span_doc(pref[2] if len(pref) > 2 else None))
            return pref
    if dialogue:
        ep = answer_episodic(q, L, ctx)
        _ct.trace("episodic", q=q, phase="first", status=ep[0], value=ep[1],
                  span_doc=_ct.span_doc(ep[2] if len(ep) > 2 else None))
        if ep[0] == "answer":
            return ep
    r = _answer_prose(q, L, ctx, depth)
    _ct.trace("prose", q=q, status=r[0], value=r[1],
              span_doc=_ct.span_doc(r[2] if len(r) > 2 else None))
    if r[0] != "abstain":
        return r
    if str(r[1]).startswith("not_answerable_from_archive"):
        return r
    # PEV is a fill-in for an abstention, never a preemption of a rule answer:
    # the specialist (or the episodic reader on a conversation) has already
    # had its say above, and a plan that does not fully verify returns None.
    planned = _answer_planned(q, L, ctx)
    if planned is not None:
        _ct.trace("planned", q=q, status=planned[0], value=planned[1],
                  span_doc=_ct.span_doc(planned[2] if len(planned) > 2 else None))
        return planned
    if not dialogue:
        ep = answer_episodic(q, L, ctx)
        _ct.trace("episodic", q=q, phase="fallback", status=ep[0],
                  value=ep[1], span_doc=_ct.span_doc(ep[2] if len(ep) > 2 else None))
        if ep[0] == "answer":
            return ep
    return r


def _latent_direct(q, ctx):
    """A typed-store answer when the opt-in latent organ clears its policy.

    Only transcript-shaped archives are served: the typed store reads turns,
    and a code or prose archive has no dated personal events to mount. The
    mount itself is recorded on the context (``_latent_mount``) whether or
    not it answers, so an ablation can tell "no mount" from "mount that did
    not clear the policy".  The policy (which ops may answer, at what
    confidence) lives in the organ: an uncertain mount falls back to the
    ordinary answer path instead of short-circuiting it.
    """
    if _latent is None or not _latent.enabled("answer"):
        return None
    if not isinstance(ctx, dict) or int(ctx.get("dialogue_turns") or 0) < 4:
        return None
    try:
        store = _latent.store_from_ctx(ctx)
        mount = _latent.mount_for_question(store, q, _latent.as_of())
    except Exception:
        return None
    if mount is None:
        return None
    ctx["_latent_mount"] = mount.to_obj()
    value = _latent.direct_answer(mount)
    if value is None:
        return None
    src = mount.records[0].source.doc if mount.records else ""
    return ("answer", value, (mount.text(), src))


_CODE_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]{3,}")
_DEFINITION_ASK_RE = re.compile(r"\b(?:implements?|defines?)\b")
_QUOTED_RE = re.compile(r"`([^`]+)`")


def absent_code_symbol(q, ctx):
    """The code-style identifier a definition question names that the
    archive does not contain, or None.

    An absent symbol is an abstention, not an invitation to answer from a
    wordy neighbour: the episodic and prose paths both happily quote a file
    that shares words with `foo_bar_capability_probe` when nothing in the
    archive carries that name. Only asked when the organ can prove absence;
    without it (or on a failed lookup) the old path stands.
    """
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    low = (q or "").lower()
    if rust is None:
        return None
    quoted = set(_QUOTED_RE.findall(low))
    # Without an implements/defines verb only an explicitly quoted name is
    # a definition question: "what file has the sql_query setting" may be
    # answered by prose that writes "SQL query", so absence of the exact
    # token must not refuse it.
    strict = not _DEFINITION_ASK_RE.search(low)
    if strict and not quoted:
        return None
    for word in _CODE_IDENT_RE.findall(low):
        if "_" not in word:
            continue
        if strict and word not in quoted:
            continue
        try:
            present = rust.has_terms(word)
        except Exception:
            present = None
        if present is False:
            return word
    return None


def _answer_planned(q, L, ctx):
    """The PEV layer's verified answer, cached per context; None means fall back.

    The plan path is allowed to be wrong about being able to answer - it is
    not allowed to break the answer path - so a plan/execute/verify failure
    is a None here, and the caller keeps its existing order.  Only a plan the
    verifier accepted (grounded, unit- and date-consistent, complete) is
    returned; an unverified plan never replaces a rule answer.
    """
    if not isinstance(ctx, dict):
        return None
    if os.environ.get("REBAR_CONSUMER_PLAN", "1").strip() == "0":
        return None
    cached = ctx.get("_planexec")
    if isinstance(cached, tuple) and cached[0] == q:
        return cached[1]
    ctx["_planexec"] = (q, None)
    try:
        r = plan_answer(q, L, ctx)[0]
    except Exception:
        r = None
    if r is not None and r[0] != "answer":
        r = None
    ctx["_planexec"] = (q, r)
    return r


def _sealed_record_answer(q, ctx, spans):
    """Answer a "sealed record for sector X" question from exact needle evidence.

    A sealed record is a lookup keyed by an exact sector identifier. The only
    admissible evidence is a statement whose sector matches the question byte
    for byte: "The sealed record for sector KESTREL-1500 reads: VAULT-...".
    When the archive holds no record for the asked sector, this abstains by
    name. It never returns another sector's code, which the ordinary
    word-anchor reader would do - "sealed", "record" and "sector" are shared
    by every needle, so a missing sector would otherwise be answered with the
    nearest sector's sentence.

    Returns ``(status, value, span)`` or None when the question is not this
    shape (so every other question keeps its existing path).
    """
    m = _SEALED_RECORD_RE.search(q or "")
    if m is None:
        return None
    sector = m.group(1)
    # The sector is the needle: require it verbatim (case-insensitive) in the
    # retrieved material, followed by the record's own "reads:" statement.
    line_re = re.compile(
        r"(?i)\bthe\s+sealed\s+record\s+for\s+sector\s+"
        + re.escape(sector) + r"\s+reads:\s*([A-Z][A-Z0-9-]{2,})\b")
    for tx, hdr in spans:
        text = tx
        if isinstance(text, (bytes, bytearray)) or hasattr(text, "decode"):
            try:
                text = text.decode("latin-1")
            except Exception:
                text = str(tx)
        else:
            text = str(tx)
        lm = line_re.search(text)
        if lm is not None:
            code = lm.group(1)
            sentence = lm.group(0).strip()
            return ("answer",
                    "The sealed record for sector %s reads: %s."
                    % (sector, code),
                    (sentence, hdr))
    # The sector is nowhere in the retrieved evidence: an explicit abstention,
    # not a fall-through to the nearest matching record.
    return ("abstain",
            "not_answerable_from_archive: no sealed record for sector %s"
            " in the archive" % sector, None)


def _answer_prose(q, L, ctx, depth=False):
    q = " ".join(q.split())
    q = _fold(q)
    q = _IDENT_FOLD_RE.sub(r"\1\2", q)
    q = " ".join(TYPO_Q.get(w, w) for w in q.split())
    # Structured QA over markdown scripture-style archives: a typed answer
    # with a verified verse citation, or an explicit unanswerable abstention.
    # Only fires when the archive really has book/chapter/verse structure.
    try:
        from . import structured_qa as _sqa
    except ImportError:
        import structured_qa as _sqa
    _sq = _sqa.answer(q, ctx)
    if _sq is not None:
        if isinstance(ctx, dict):
            ctx["_structured_qa_result"] = _sq
        return _sq
    if _arith_only(q):
        return ("abstain",
                "arithmetic is not something the archive can do; it needs a calculator tool",
                None)
    if _conversational(ctx):
        # memory first on a conversation archive: the document-QA branches
        # below answer about a text's subject, while these questions are
        # about the speaker's own history
        hit = memory_span(q, ctx.get("doc"))
        if hit:
            return ("answer", hit[0], (hit[1], "memory"))
    t = qtype(q)
    if t == "process":
        # an explanation with attested structure is answered as a walk-through
        # plus a diagram; anything thinner falls back to the definition path
        # rather than forcing a picture onto a one-line answer. The switch is
        # for measurement: off reproduces the definition-only behaviour.
        if os.environ.get("REBAR_PROCESS_EXPLAIN", "1") != "0":
            r = process_answer(q, L, ctx, depth)
            if r is not None:
                return r
        t = "whatis"
    if t == "whatis":
        rq, rerr = resolve_bare_number(q, ctx)
        if rerr:
            return ("abstain", rerr, None)
        q = rq
        _who = _who_early_answer(q, ctx)
        if _who is not None:
            return _who
    stems = anchor_stems(q)
    # a named ident (H064, R116) IS the subject for a retrieval question:
    # the span whose heading defines it outranks any topical retrieval -
    # "H064 architecture" must answer from H064's own page, not from the
    # system architecture page that matches the topic word alone. The
    # what-is machinery (renames, dispositions, ask-backs) keeps its own
    # ident flow; idents here compare zero-padding-free (q12 == q012).
    if t in ("doc", "diagram"):
        r = _answer_ident(q, L, ctx, depth, t)
        if r is not None:
            return r
    if t == "doc":
        return _answer_doc(q, L, ctx)
    if t in ("unknown", "choice", "date", "count"):
        _cd = _creation_day_answer(q, ctx)
        if _cd is not None:
            return _version_honest(_cd, ctx, stems)
    r = _answer_list(q, ctx, depth)
    if r is not None:
        return r
    if t == "diagram":
        return _answer_diagram(q, L, ctx, depth, stems, ())
    spans = ranked_spans(q, L, ctx, k=20)
    if not spans:
        return ("abstain", "no document retrieved", None)
    if isinstance(ctx, dict):
        # the extractive view (answer_span) arbitrates over the same evidence
        # this reader saw; a second retrieval would be a different decision.
        ctx["_prose_spans"] = spans
    # A sealed-record question is an exact needle lookup: answer it here, from
    # exact sector evidence, before the typed readers below can fall back to a
    # nearest-sector sentence. This is the only path where an absent sector
    # abstains instead of answering with another sector's code.
    _sealed = _sealed_record_answer(q, ctx, spans)
    if _sealed is not None:
        return _sealed
    if t == "verify":
        return _answer_verify(q, ctx, depth, stems, spans)
    if t == "choice":
        return _answer_choice(q, ctx, depth, stems, spans)
    present = stems & stemvocab(ctx)
    missing = stems - present
    if missing and not (len(present) * 2 >= len(stems) and present):
        return ("abstain", "subject not in archive: %s"
                % ", ".join(_subject_names(q, missing)), None)
    if len(stems) > 1 and t not in ("diff", "sum", "verify", "count") \
            and not join_on_record(stems, ctx):
        if not join_on_record(present, ctx):
            # The one-span join refuses a relationship spread over documents.
            # Ask for the multi-span verdict before refusing: every stem
            # attested and the spans connected through selective bridges is
            # a join on record, and its evidence is kept for citation.
            mj = join_on_record_multi(stems, ctx)
            if not (mj and mj.get("join")):
                return ("abstain", "subject combination not on record: %s"
                        % ", ".join(_subject_names(q, stems)), None)
            ctx["_multi_join"] = mj
            # Answer from the joined chain: the evidence spans are the ones
            # the relationship actually lives in, so a bridge entity the
            # question never names (an owner, a project) cannot be outvoted
            # by every other section that happens to share a topic word.
            joined_spans = _multi_join_spans(mj, ctx)
            if joined_spans:
                spans = joined_spans
    if t == "diff":
        out = _answer_diff(q, ctx, depth, stems, spans)
    elif t == "date":
        out = _answer_date(q, ctx, depth, stems, spans)
    elif t == "money":
        out = _answer_money(q, ctx, depth, stems, spans)
    elif t == "count":
        out = _answer_count(q, ctx, depth, stems, spans)
    elif t == "sum":
        out = _answer_sum(q, ctx, depth, stems, spans)
    elif t == "expire":
        out = _answer_expire(q, ctx, depth, stems, spans)
    elif t == "name":
        out = _answer_name(q, ctx, depth, stems, spans)
    elif t == "whatis":
        out = _answer_whatis(q, ctx, depth, stems, spans)
    else:
        out = ("abstain", "unknown question type", None)
    if out[0] == "abstain" and spans:
        # The typed prose reader is the last prose stage before the episodic
        # fallback: the specialist had its say and refused, and the reader
        # gets the same evidence with a coverage support gate.  A sentence
        # that carries too little of the question abstains (None), so this
        # can add an answer but cannot make a refusal into a guess.
        try:
            from . import prose_reader as _pr
        except ImportError:
            import prose_reader as _pr
        if _pr.enabled():
            got = _pr.read(q, spans)
            if got:
                out = ("answer", got["value"],
                       (got["sentence"], spans[0][1] if spans else ""))
    return _version_honest(out, ctx, stems)


def _anchored_line(text, stems):
    """The line of `text` carrying the most anchor stems, cleaned and capped."""
    best, score = "", 0
    for line in text.splitlines():
        got = len(anchor_matches(line, stems)) if stems else 0
        if got > score:
            best, score = line, got
    return md_clean(best)[:200]


def _version_honest(result, ctx, stems):
    """A latest-version answer must say so when older versions are on record.

    The context package reports a conflict for every evidence document that
    has an older stored version. Returning the latest value as if it were the
    only one is the silent overwrite this prevents: the answer becomes a
    conflict carrying each version's anchored line, or - when no second
    excerpt is available - the latest value annotated with its source
    version. The version is provenance, never a replacement for the value.
    """
    status, value, span = result
    if status != "answer" or not isinstance(ctx, dict):
        return result
    pkg = ctx.get("_context_package") or {}
    conflicts = (pkg.get("verification") or {}).get("conflicts") or []
    if not conflicts or not isinstance(span, tuple) or len(span) < 2:
        return result
    doc = span[1]
    filemap = ctx.get("rust_filemap") or {}
    rev = {v: k for k, v in filemap.items()}
    doc_id = rev.get(doc, doc)
    if not any(c.startswith("%s#" % doc_id) for c in conflicts):
        return result
    groups = {}
    for ev in pkg.get("evidence") or []:
        if ev.get("doc_id") != doc_id:
            continue
        groups.setdefault(int(ev.get("version", 1)), []).append(ev.get("excerpt") or "")
    if len(groups) >= 2:
        latest = max(groups)
        parts = []
        for ver in sorted(groups, reverse=True):
            line = _anchored_line("\n".join(groups[ver]), stems)
            if not line:
                line = str(value) if ver == latest else "older version on record"
            parts.append("v%d: %s" % (ver, line))
        return ("conflict", "; ".join(parts), span)
    if groups:
        latest = max(groups)
        return ("answer", "%s (source %s v%d)" % (value, doc, latest), span)
    return result


def _multi_join_spans(mj, ctx):
    """[(section text, doc_id)] for a multi-span join's evidence, in order.

    The evidence is re-read from the archive by exact range: the join span
    may not be in the fused retrieval list at all, and a multi-hop answer
    must be able to cite the span that carries the bridge.
    """
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    filemap = (ctx.get("rust_filemap") or {}) if isinstance(ctx, dict) else {}
    out = []
    for sp in (mj or {}).get("spans") or []:
        doc_id = sp.get("doc_id")
        try:
            data = rust.fetch_bytes(doc_id, int(sp.get("version", 1)),
                                    int(sp.get("start", 0)),
                                    int(sp.get("end", 0)))
        except Exception:
            continue
        text = data.decode("latin-1") if isinstance(data, (bytes, bytearray)) else str(data)
        # Same header shape as ranked_spans: the file name, not the slug.
        out.append((text, filemap.get(doc_id, doc_id)))
    return out


def answer_span(q, L, ctx, depth=False):
    """Extractive answer view: a grounded minimal phrase, else abstain.

    Two readers see the same evidence: the consumer answer reduced by the
    typed span finalizer, and the coverage-gated prose reader.  Selection
    between them is the type-aware policy in
    :func:`answer_select.span_choice`; an answer neither reader supports is
    an abstention, never the longer of two guesses.
    """
    status, value, span = answer(q, L, ctx, depth=depth)
    spans = ctx.pop("_prose_spans", None) if isinstance(ctx, dict) else None
    # A conflict names two values, not one: it is not a grounded span and the
    # extractive view must not hand it back as an answer.  It is still read
    # (the finalizer may find one typed phrase), but a conflict that no reader
    # turns into a span is an abstention.
    short = minimal_span(q, value) if status in ("answer", "conflict") else None
    got = None
    if spans:
        try:
            from . import prose_reader as _pr
        except ImportError:
            import prose_reader as _pr
        got = _pr.read(q, spans) if _pr.enabled() else None
    reader = got["value"] if got else None
    try:
        from . import answer_select as _as
    except ImportError:
        import answer_select as _as
    chosen = _as.span_choice(q, short, reader,
                             support=_value_support(q, value),
                             evidence=bool(spans))
    if chosen is None:
        if status == "conflict":
            return ("abstain", "conflict is not a grounded span", None)
        if status != "answer":
            return status, value, span
        return ("abstain", "no grounded span after arbitration", None)
    # No-answer calibration: the answer's confidence is its sentence support
    # scaled by how strongly that sentence matched.  A specialist answer that
    # the reader did not confirm has no sentence score, so it cannot pass a
    # calibrated gate - measured on dev, specialist-only answers are wrong far
    # more often than right.
    confirmed = bool(got and _as.agrees(chosen, got["value"]))
    support = got["support"] if confirmed else _value_support(q, value)
    top_score = got["score"] if confirmed else 0.0
    mode = _as.gate_mode()
    allow, conf, thr = _as.gate(q, chosen, support=support,
                               top_score=top_score, mode=mode)
    if mode == "shadow":
        try:
            from . import coverage_trace as _ct
        except ImportError:
            import coverage_trace as _ct
        _ct.trace("qa_gate", q=q, value=chosen, confidence=conf,
                  threshold=thr, support=support, top_score=top_score)
    if not allow:
        return ("abstain", "no-answer gate: confidence %.3f < %.2f"
                % (conf, thr), None)
    return ("answer", chosen, span)


def _value_support(question, value):
    """Fraction of the question's content stems in the answer's best sentence."""
    if not isinstance(value, str):
        return 0.0
    try:
        from . import prose_reader as _pr
        from . import episodic_scoring as _es
    except ImportError:
        import prose_reader as _pr
        import episodic_scoring as _es
    body = re.sub(r"^\*\*[^*]+\*\*\s*", "", value).strip()
    if not body:
        return 0.0
    sent = _pr._sentences(body)
    if not sent:
        return 0.0
    terms = _es._qterms(question)
    best = max(sent, key=lambda s: _es._score(s, terms, {}, {}, question,
                                             _es._qtype(question)))
    return _pr.support(question, best, terms)


def answer_memory(q, doc):
    """Personal-history fallback over the ingested archive text."""
    # Whole-archive computation first: a sum/count/difference over every
    # session is more complete than one memory sentence, and this fallback
    # has the full document even when retrieval only saw a few chunks.
    agg = None
    op = ""
    try:
        try:
            from . import event_organ as _eo
            from . import consumer_calendar as _cal
            from .consumer_aggregate import (aggregate_intent as _ai,
                                             demand as _demand)
        except ImportError:
            import event_organ as _eo
            import consumer_calendar as _cal
            from consumer_aggregate import (aggregate_intent as _ai,
                                            demand as _demand)
        if _ai(q):
            _unit, op, _head = _demand(q)
            agg = _eo.aggregate_for_doc(q, doc, today=_cal.today())
    except Exception:
        agg = None
    hit = memory_span(q, doc)
    if agg:
        take = hit is None
        if not take and op in ("sum", "diff", "avg", "min", "max", "pct",
                               "each"):
            take = True
        if not take:
            try:
                from . import episodic_scoring as _es
                take = not _es._fits(str(hit[0]), _es._want(q))
            except Exception:
                take = False
        if take:
            try:
                _sentence = _eo.evidence_sentence(q, doc, str(agg))
            except Exception:
                _sentence = ""
            res = canonical_result(("answer", str(agg),
                                    (_sentence, "memory")))
            res = _realized(q, res)
            return _abstain_checked(q, {}, res)
    if hit is None:
        return ("abstain", "no personal-memory span", None)
    value, sentence = hit
    # The memory reader's own value is often a bare number ("2") where the
    # sentence states the full quantity ("about two hours each day"), or the
    # name of a field ("100") without the asked attribute ("level 100").
    # Re-read the evidence sentence with the episodic extractor, which knows
    # the asked surface shape, and prefer its value only when it is a
    # grounded phrase of that shape and it extends the reader's value (or
    # the reader's value does not have the asked shape at all).
    try:
        try:
            from . import episodic_extract as _ee
            from . import episodic_scoring as _es
        except ImportError:
            import episodic_extract as _ee
            import episodic_scoring as _es
        terms = _es._qterms(q)
        qtype = _es._qtype(q)
        want = _es._want(q)
        alt = _ee._extract(sentence, q, qtype, terms)
        if alt and _ee._plausible(alt, qtype, q, terms):
            av = str(alt).strip().lower()
            mv = str(value).strip().lower()
            grounded = bool(av) and av in str(sentence).lower()
            extends = bool(mv) and mv in av and \
                len(av.split()) <= len(mv.split()) + 3
            if grounded and _es._fits(alt, want) and (
                    not _es._fits(str(value), want) or extends):
                value = alt
    except Exception:
        pass
    res = canonical_result(("answer", value, (sentence, "memory")))
    res = _realized(q, res)
    return _abstain_checked(q, {}, res)

if __name__ == "__main__":
    import tempfile
    try:
        from .bench_data import BENCH, doc
    except ImportError:
        from bench_data import BENCH, doc
    try:
        from .ingest import ingest_files as _ingest_files
    except ImportError:
        from ingest import ingest_files as _ingest_files
    _raw = doc if isinstance(doc, (bytes, bytearray)) else str(doc).encode("latin-1")
    with tempfile.TemporaryDirectory() as _td:
        _p = os.path.join(_td, "bench.md")
        with open(_p, "wb") as _f:
            _f.write(_raw)
        _doc2, L, ctx = _ingest_files([_p])
        ok = wrong = abst = na = 0
        print("%-58s %-9s %s" % ("question", "outcome", "value"))
        print("-" * 110)
        for it in BENCH:
            if it.get("needs_model"):
                na += 1
                print("%-58s %-9s %s" % (it["q"][:58], "MODEL", it["gold"]))
                continue
            kind, val, span = answer(it["q"], L, ctx)
            g = it["gold"] or ""
            gpart = g.split("=")[-1] if it["type"] == "inference" else g
            keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", gpart)
            if kind in ("abstain", "conflict"):
                good = (it["type"] == "unanswerable" and kind == "abstain") or \
                       (it["type"].endswith("(conflict)") and kind == "conflict")
                if good:
                    ok += 1
                else:
                    abst += 1
            else:
                good = all(k in str(val) for k in keys) if keys else (str(val) in g or g in str(val))
                if good:
                    ok += 1
                else:
                    wrong += 1
            print("%-58s %-9s %s" % (it["q"][:58], kind, str(val)[:46]))
        print("-" * 110)
        print("ok %d | wrong %d | abstained %d | model-only %d | total %d" % (ok, wrong, abst, na, len(BENCH)))
        print("REGRESSION: %s" % ("9/9" if (ok == 9 and wrong == 0) else "BROKEN - investigate before any claim"))
        print("EXTRACT-DONE")
        try:
            ctx["rust"].close()
        except Exception:
            pass
