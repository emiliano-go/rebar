"""episodic submodule: episodic_ledger (split of consumer_episodic.py)."""
from core_py.loud import fell_back as _fell_back
import re

try:
    from . import consumer_calendar as CAL
    from .consumer_text import ranked_spans, token_stem
    from .consumer_aggregate import (aggregate_answer, archive_spans,
                                     aggregate_intent, demand)
    from . import ledger as LED
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from consumer_text import ranked_spans, token_stem
    from consumer_aggregate import (aggregate_answer, archive_spans,
                                    aggregate_intent, demand)
    import ledger as LED
try:
    from .episodic_temporal import WHOLE_ARCHIVE_MAX_BYTES, _all_turns, _days_between, _dur_text, _duration_answer, _interval, _latest_value, _list_item_answer, _needs_full_evidence, _order_events, _ordinal_pick, _preference_summary, _state_question, _table_lookup, _turn_mention_date  # noqa: F401
    from .episodic_extract import _DUR_Q, _absolute_date, _alternatives, _duration_anchors, _extract, _in_window, _plausible, _ranked_sentences, _stated_start, _sum_money, _target_window, _temporal_choice  # noqa: F401
    from .episodic_scoring import _NOW_CUES, _PAST_CUES, _STOP, _STRICT_WANTS, _fits, _qterms, _qtype, _speaker_target, _stem_seq, _turns, _want  # noqa: F401
    from .episodic_turns import _date_key, _sections_of  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from episodic_temporal import WHOLE_ARCHIVE_MAX_BYTES, _all_turns, _days_between, _dur_text, _duration_answer, _interval, _latest_value, _list_item_answer, _needs_full_evidence, _order_events, _ordinal_pick, _preference_summary, _state_question, _table_lookup, _turn_mention_date  # noqa: F401
    from episodic_extract import _DUR_Q, _absolute_date, _alternatives, _duration_anchors, _extract, _in_window, _plausible, _ranked_sentences, _stated_start, _sum_money, _target_window, _temporal_choice  # noqa: F401
    from episodic_scoring import _NOW_CUES, _PAST_CUES, _STOP, _STRICT_WANTS, _fits, _qterms, _qtype, _speaker_target, _stem_seq, _turns, _want  # noqa: F401
    from episodic_turns import _date_key, _sections_of  # noqa: F401
try:
    from . import answer_shape as _shape
except ImportError:  # loaded flat (script/test path)
    import answer_shape as _shape

def _fmt_days(days, unit):
    if unit == "day":
        return "%d %s" % (days, "day" if days == 1 else "days")
    if unit == "week":
        if days % 7 == 0:
            return "%d weeks" % (days // 7)
        return "%.1f weeks" % (days / 7.0)
    if unit == "month":
        n = int(round(days / 30.0))
        return "%d months" % n
    if unit == "year":
        if days % 365 == 0:
            return "%d years" % (days // 365)
        return "%.1f years" % (days / 365.0)
    return "%d days" % days

def _answer_interval(q, turns, ref):
    """A computed interval between two dated events, or None."""
    parsed = _interval(q)
    if not parsed:
        return None
    unit, a, b = parsed
    ma = _turn_mention_date(turns, a, ref)
    if not ma:
        return None
    if b is None:
        if not re.search(r"\b(?:ago|since)\b", q, re.I):
            return None
        if not ref:
            return None
        days = _days_between(ma[0], ref)
        if days is None or days < 0:
            return None
        return _fmt_days(days, unit)
    mb = _turn_mention_date(turns, b, ref)
    if not mb:
        return None
    days = _days_between(ma[0], mb[0])
    if days is None:
        return None
    return _fmt_days(abs(days), unit)

def _archive_vocab(ctx, turns):
    """Every stem the archive contains, for the missing-evidence gate.

    Judged over the whole archive when it is small enough to read: a subject
    absent from the log is absent whatever the retrieval window happened to
    keep, and that is the difference between "I don't know" and inventing the
    nearest thing. A large archive falls back to the retrieved turns.
    """
    doc = (ctx or {}).get("doc")
    secs = _sections_of(ctx)
    if doc is not None and secs:
        total = max(end for _f, _s, end, _n in secs)
        if total <= WHOLE_ARCHIVE_MAX_BYTES:
            # the archive text and its stems do not change while this view is
            # loaded, and every question asks for the same vocabulary: keep it
            # on ctx instead of re-reading and re-stemming the archive per turn
            key = (id(doc), total)
            cached = ctx.get("_archive_vocab_cache") if isinstance(ctx, dict) else None
            if cached is not None and cached[0] == key:
                return cached[1]
            try:
                raw = doc[:total]
                text = (raw.decode("latin-1")
                        if isinstance(raw, (bytes, bytearray)) else str(raw))
                freq = _freq_of(_stem_seq(text))
                if isinstance(ctx, dict):
                    ctx["_archive_vocab_cache"] = (key, freq)
                return freq
            except Exception:
                _fell_back()
                pass
    vocab = []
    for t in turns:
        vocab.extend(_stem_seq(t["text"]))
    return _freq_of(vocab)

def _freq_of(tokens):
    from collections import Counter
    return Counter(tokens)

_QFRAME = {token_stem(w) for w in """long current currently recent recently
name trip plan planning going went visit visiting time times day days week
weeks month months year years old new first last next many much often""".split()}

def _subject_terms(q, terms, freq):
    """The question's subject terms, rarest-first.

    The subject is not the rarest word blindly - "how long", "my current
    apartment", "planning my trip" all carry words the archive rarely says
    without being what is asked about. Two signals are used: the first
    content word after a possessive ("my hamster"), and the rarest term that
    is not question framing. Either being absent from the log means the log
    does not hold what was asked.
    """
    out = []

    def add(t):
        if t and t not in out:
            out.append(t)

    if re.search(r"\b(?:my|our)\b", q or "", re.I):
        for m in re.finditer(r"\b(?:my|our)\s+((?:[A-Za-z0-9'-]+\s+){0,4})",
                            q, re.I):
            for w in re.findall(r"[A-Za-z0-9'-]+", m.group(1)):
                st = token_stem(w.lower())
                if st in terms and st not in _QFRAME:
                    add(st)
                    break
    cands = [t for t in terms if t not in _QFRAME] or list(terms)
    if cands:
        add(min(cands, key=lambda t: freq.get(t, 0)))
    return out

_LED_STATE = ("attribute", "state", "preference")

_LED_STATE_VERBS = {"have", "has", "had", "own", "weigh", "cost", "like",
                     "love", "prefer", "want", "need", "use", "live", "work",
                     "feel", "drive", "keep"}

def _led_stems(text):
    """Content stems with singular/plural folded together.

    The archive writes "wedding" once and the question says "weddings";
    the stemmer strips one suffix, so both forms are added on both sides
    instead of changing the shared stemmer for everyone.
    """
    out = set()
    for w in re.findall(r"[a-z0-9']+", str(text).lower()):
        if w in _STOP or len(w) < 2:
            continue
        out.add(token_stem(w))
        # only words inflect: '13' and '13s' are different tokens (a model
        # number versus a count), and folding them together made a date's
        # day match the number in a device name.
        if w.isalpha():
            out.add(token_stem(w[:-1] if w.endswith("s") and len(w) > 3
                               else w + "s"))
    return out

def _led_name_stems(text):
    """Stems of the words in a name; a bare number is not a name.

    "Dell XPS 13" must not match an entry that merely mentions 13, so the
    numeric stems are dropped whenever the name has word stems to match on.
    """
    allst = _led_stems(text)
    alpha = {s for s in allst if not s.isdigit()}
    return alpha or allst

def _led_text(e):
    return " ".join(str(e.get(f) or "") for f in
                    ("subject", "predicate", "value", "unit"))

def _led_fmt(value, unit):
    unit = (unit or "").lower()
    if unit in ("dollars", "dollar", "usd"):
        return ("$%d" % round(value) if abs(value - round(value)) < 0.005
                else "$%.2f" % value)
    if unit == "days":
        return "%g days" % value
    return "%g" % value

def _led_order(q, led):
    """Which of the named alternatives happened first (or last)."""
    alts = _alternatives(q)
    if len(alts) < 2:
        return None
    low = q.lower()
    first = bool(re.search(r"\b(?:first|earlier|before|older)\b", low))
    if not first and not re.search(r"\b(?:last|later|after|newer|"
                                   r"most recent)\b", low):
        return None
    if _DUR_Q.search(q) or re.search(r"\bhow (?:many|much|long)\b", low):
        return None  # a duration question asks for a span, not a pick
    qst = _led_stems(q)
    dated = []
    for alt in alts:
        want = _led_name_stems(alt)
        if not want:
            return None
        cands = [e for e in led.entries if e["speaker"] in ("", "user")
                 and LED.entry_date(e)
                 and want & _led_name_stems(" ".join(
                     (e["subject"], str(e["value"]))))]
        if not cands:
            return None
        # the question's own verb/context says WHICH mention of the entity it
        # means: "which device did I GOT first" is the acquisition, not an
        # earlier turn that merely planned to bring the same device along.
        best = max(len(_led_stems(_led_text(e)) & qst) for e in cands)
        days = sorted(LED.entry_date(e) for e in cands
                      if len(_led_stems(_led_text(e)) & qst) >= best)
        dated.append((days[0] if first else days[-1], alt))
    dated.sort()
    if len({d for d, _ in dated}) < len(dated):
        return None  # a tie is not an ordering
    return dated[0][1] if first else dated[-1][1]

def _led_ago(q, led, today):
    """How many <unit> ago did I <event>: event date to the question date."""
    m = re.search(r"\bhow (?:many|long)\s+(\w+)\s+ago\b", q, re.I)
    if not m or not today:
        return None
    skip = _led_stems("how many much long ago did do have has had the a an "
                      "of in on at to for i my me")
    want = {s for s in _qterms(q) if s not in skip}
    if not want:
        return None
    cands = [e for e in led.entries if LED.entry_date(e)
             and want & _led_stems(_led_text(e))]
    if not cands:
        return None
    past = _PAST_CUES.search(q) and not _NOW_CUES.search(q)
    e = led.earliest(cands) if past else led.latest(cands)
    d = LED.entry_date(e)
    if not d:
        return None
    days = CAL.day_diff(d, today)
    if days < 0:
        return None
    return _dur_text(days, q, d, today, ago=True, hint=m.group(1).lower())

def _led_day(led, phrase):
    """The day best supported for a phrase: most shared stems, then first.

    A phrase from the question is not a document line, so it is matched
    against the entry's whole statement and the best overlap wins; a tie
    goes to the earlier day, because a memory question about a first
    occurrence should not be answered by a later restatement.
    """
    want = _led_stems(phrase)
    if not want:
        return None
    cands = []
    for e in led.entries:
        if not LED.entry_date(e):
            continue
        shared = want & _led_stems(_led_text(e))
        # a phrase with several content words needs more than one shared word:
        # "Walk for Hunger event" and "Coastal Cleanup event" both say "event"
        if len(shared) < min(2, len(want)):
            continue
        cands.append(e)
    if not cands:
        return None
    best = max(cands, key=lambda e: (
        len(want & _led_stems(_led_text(e))),
        tuple(-x for x in LED.entry_date(e))))
    return LED.entry_date(best)

def _led_interval(q, led, today):
    """The span a duration question asks for, from the dated statements."""
    got = _duration_anchors(q)
    if not got:
        return None
    kind, a, b = got
    if kind == "ago":
        return _led_ago(q, led, today)
    da = _led_day(led, a)
    if not b:
        # one activity: the span of its dated mentions ("how long did it take")
        want = _led_stems(a)
        cands = [e for e in led.entries if LED.entry_date(e)
                 and want & _led_stems(_led_text(e))]
        days = sorted(LED.entry_date(e) for e in cands)
        if len(days) < 2:
            return None
        return _dur_text(CAL.day_diff(days[0], days[-1]), q, days[0], days[-1])
    db = _led_day(led, b)
    if not da or not db:
        return None
    if kind == "since":
        # "how long had I been X when I Y": the start of X, not the day the
        # archive happens to mention it - a statement "I've been doing X for
        # two months" dates the start two months before it was said.
        want = _led_stems(a)
        cands = [e for e in led.entries if LED.entry_date(e)
                 and want & _led_stems(_led_text(e))]
        for e in sorted(cands, key=LED.entry_date):
            day = LED.entry_date(e)
            start = _stated_start((e.get("evidence_span") or {}).get("text")
                                  or "", day)
            if start and start != day:
                da = start
                break
    return _dur_text(abs(CAL.day_diff(da, db)), q, min(da, db), max(da, db))

def _led_state(q, led, qtype):
    """The current - or explicitly previous - value of a named state."""
    if not _state_question(q, qtype):
        return None
    # an aggregation question ("how many X do I have") is computed by the
    # count arm; reading it as one state's value would answer a total with
    # the last single statement.
    if qtype in ("count", "money", "duration", "choice") or re.search(
            r"\bhow (?:many|much)\b", q, re.I):
        return None
    # "what did I bake for the party" asks about an ACTION, not about a
    # state: an attribute entry that merely shares the party words (the
    # party "was a huge hit") is context, not the answer. Only a verb the
    # state model actually reads keeps the arm open.
    m = re.search(r"\b(?:did|do|does|have|had)\s+i\s+([a-z]+)\b", q, re.I)
    if m and m.group(1).lower() not in _LED_STATE_VERBS:
        return None
    terms = set(_qterms(q))
    if not terms:
        return None
    entries = [e for e in led.entries if e["kind"] in _LED_STATE
               and terms & _led_stems(_led_text(e))]
    if not entries:
        return None
    groups = {}
    for e in entries:
        groups.setdefault((e["subject"], e["predicate"]), []).append(e)

    def score(group):
        subj = _led_stems(group[0]["subject"])
        return (len(subj & terms) * 3
                + max(len(_led_stems(str(e["value"])) & terms) for e in group)
                + (1 if any(e["supersedes"] for e in group) else 0))

    key = max(groups, key=lambda k: (score(groups[k]),
                                    max(LED.entry_date(e) or (0, 0, 0)
                                        for e in groups[k])))
    group = groups[key]
    prev = bool(re.search(r"\b(?:previous|previously|used to|before|earlier|"
                          r"former|formerly|last time)\b", q, re.I)) \
        and not _NOW_CUES.search(q)
    e = led.latest(group, offset=1 if prev else 0)
    if not e or not e["value"] or e["value"].lower() in ("yes", "no"):
        return None
    if e["polarity"] < 0:
        return None  # a negated state's value is not the value
    val = e["value"]
    if e["unit"] and e["unit"] != "count" and re.match(r"^-?\d", val):
        val = "%s %s" % (val, e["unit"])
    return val

_ANCHOR_Q = re.compile(
    r"\b(before|after|since|prior to|by the time)\b\s+(?:the\s+)?"
    r"(.{2,70}?)(?:\s*[?.!]|$)", re.I)

def _led_anchor(led, q):
    """(date, side) for a before/after/since anchor the question names.

    "How many charity events did I attend before the Run for the Cure"
    is a count over a date window, and the window's edge is the anchor
    event's own date - the filter_date operation of the ledger.
    """
    m = _ANCHOR_Q.search(q)
    if not m:
        return None, ""
    raw = m.group(1).lower()
    side = "before" if raw in ("before", "prior to", "by the time") else raw
    return _led_day(led, m.group(2)), side

def _led_count(q, led, head):
    """Distinct events, or the total of stated counts, for "how many"."""
    hst = _led_stems(head or "")
    if not hst:
        return None
    anchor, side = _led_anchor(led, q)

    def keep(e):
        if not anchor:
            return True
        d = LED.entry_date(e)
        if not d:
            return False
        if side == "before":
            return d < anchor
        if side == "after":
            return d > anchor
        return d <= anchor

    counts = [e for e in led.entries
              if e["kind"] == "count" and e["speaker"] in ("", "user")
              and keep(e) and hst & _led_stems(e["subject"])]
    if counts:
        return "%d" % led.count(counts)
    states = [e for e in led.entries
              if e["kind"] == "state" and e["predicate"] == "have"
              and e["speaker"] in ("", "user") and keep(e)
              and hst & _led_stems(e["subject"])]
    if states:
        groups = {}
        for e in states:
            groups.setdefault(e["subject"], []).append(e)
        total, found = 0.0, False
        for group in groups.values():
            e = led.latest(group)
            n = CAL._num(e["value"]) if e and e["value"] else None
            if n is not None:
                total += n
                found = True
        if found:
            return "%g" % total
    evs = [e for e in led.entries
           if e["kind"] in ("temporal", "event") and e["speaker"] in ("", "user")
           and keep(e) and hst & _led_stems(e["subject"])]
    if evs:
        # restatements of one event share most of their subject words; a
        # greedy Jaccard cluster counts "Rachel's wedding was beautiful"
        # once with "attended Rachel's wedding"
        clusters = []
        for e in evs:
            st = _led_stems(e["subject"])
            for c in clusters:
                if len(st & c) / float(max(1, len(st | c))) >= 0.5:
                    c |= st
                    break
            else:
                clusters.append(set(st))
        if clusters:
            return "%d" % len(clusters)
    return None

def _led_sum(q, led, terms, unit, op):
    """The total of the typed amounts that match the question's topic."""
    if op != "sum":
        return None
    entries = [e for e in led.entries
               if e["kind"] == "sum" and e["speaker"] in ("", "user")
               and set(terms) & _led_stems(_led_text(e))]
    if len(led._distinct(entries)) < 2:
        return None  # one statement is a lookup, not an aggregation
    got = led.sum(entries, unit)
    if not got:
        return None
    value, u = got
    return _led_fmt(value, u)

def ledger_answer(q, led, today=None):
    """One answer computed from the structured sidecar, or None.

    None is the contract: it means the ledger has no confident answer, not
    that the question is unanswerable, and the caller keeps its ordinary
    reader. The arms run from the most specific question shape to the most
    general, because a count question can also look like a state question.
    """
    if not led:
        return None
    try:
        led = LED.LedgerIndex.from_dict(led)
    except Exception:
        _fell_back()
        return None
    if not led:
        return None
    today = today or CAL.today()
    terms = set(_qterms(q))
    if not terms:
        return None
    unit, op, head = demand(q)
    qtype = _qtype(q)
    for arm in (
            lambda: _led_order(q, led),
            lambda: _led_interval(q, led, today),
            lambda: _led_count(q, led, head) if op == "count" else None,
            lambda: _led_sum(q, led, terms, unit, op),
            lambda: _led_state(q, led, qtype),
    ):
        got = arm()
        if got:
            return got
    return None

def _claim_turns(q, led, turns):
    """The ledger's matching claims rendered as extra evidence turns.

    Retrieval returns a few windows; the turn that states the answer may not
    be one of them. The claim log in the ledger holds every turn read once,
    so its matches are shaped exactly like retrieved turns (speaker, date,
    file, text) and can be handed to the same reader. A claim whose sentence
    is already inside a retrieved turn is dropped: the reader must not read
    the same sentence twice and call it corroboration.

    ``led`` is read through its own interface rather than rebuilt with
    ``LedgerIndex.from_dict``: the consumer is importable both as a package
    and flat, and a process can hold two copies of this module whose classes
    are the same code but not the same object. An interface call works for
    both; an isinstance rebuild would silently return an empty ledger.
    """
    try:
        if isinstance(led, dict):
            led = LED.LedgerIndex.from_dict(led)
        rows = led.evidence(q)
    except Exception:
        _fell_back()
        return []
    if not rows:
        return []
    seen = {(t.get("text") or "").strip().lower() for t in turns}
    out = []
    for i, row in enumerate(rows):
        text = (row.get("text") or "").strip()
        low = text.lower()
        if not text or any(low in s or s in low for s in seen if s):
            continue
        seen.add(low)
        out.append({"rank": 1000 + i,
                    "file": row.get("doc_id") or "",
                    "session": row.get("session_id") or "",
                    "speaker": row.get("speaker") or "",
                    "date": _date_key(row.get("date") or ""),
                    "date_text": row.get("date") or "",
                    "text": text})
    return out

def answer_episodic(q, L, ctx, k=None):
    """Answer a conversational-memory question from the dated archive.

    Returns answer()'s triple: ("answer", value, span), or an abstention
    that names what was missing.
    """
    if isinstance(ctx, dict):
        ctx.pop("_ep_spans", None)
        ctx.pop("_ep_turns", None)
    # the question's answer-format instructions are not searched or read; the form they name
    # is applied to the value found, and only that value is written in that form
    result = _answer_episodic(_shape.strip_format(q), L, ctx, k=k)
    if result[0] == "answer" and _named_form(q):
        value = _shape_value(q, result[1])
        result = (result[0], value, result[2])
    try:
        from . import coverage_first as _cf
    except ImportError:
        import coverage_first as _cf
    spans = (ctx or {}).pop("_ep_spans", None) if isinstance(ctx, dict) else None
    turns = (ctx or {}).pop("_ep_turns", None) if isinstance(ctx, dict) else None
    if (result[0] == "answer" and spans and turns
            and _cf.enabled("evidence")):
        result = (result[0], result[1],
                  _cf.pack_evidence(spans, turns, result[2]))
    return result


def _named_form(q):
    """Whether the question names a written form answer_shape can write (a clock time, a sorted list)."""
    return bool(re.search(r"\bHH:MM\b|\balphabetical order\b", q, re.I))


def _shape_value(q, value):
    """The answer in the written form the question names; the value unchanged when the form
    cannot be written from it (the reader's own value is never replaced by a guess)."""
    if not isinstance(value, str) or not value:
        return value
    got = _shape.shaped(q, value)
    return got if got else value


def _answer_episodic(q, L, ctx, k=None):
    """The reader behind :func:`answer_episodic`, before coverage packing."""
    spans = ranked_spans(q, L, ctx, k=k or 40)
    if not spans:
        return ("abstain", "no document retrieved", None)
    try:
        from . import coverage_first as _cf
    except ImportError:
        import coverage_first as _cf
    if _cf.enabled("merge"):
        # every session this turn's searches found is part of the working
        # set, not only the ones the last search returned
        spans = _cf.merge_spans(spans, ctx)
    turns = _turns(spans, ctx)
    if not turns:
        return ("abstain", "no conversational turn retrieved", None)
    if _cf.enabled("order"):
        turns = _cf.order_turns(turns)
    if isinstance(ctx, dict):
        # The selection stage after the answer runs over the same turns; it
        # must not retrieve a second time to see what the reader saw.
        ctx["_answer_turns"] = turns
    if isinstance(ctx, dict) and _cf.enabled("evidence"):
        # the coverage packer reads these after the reader decided; a
        # diagnostic stash, consumed and removed by answer_episodic
        ctx["_ep_spans"] = spans
        ctx["_ep_turns"] = turns
    terms = _qterms(q)
    if not terms:
        return ("abstain", "question names no subject", None)
    whole = _all_turns(ctx) if _needs_full_evidence(q) else None
    # Arithmetic over the log (a total, a difference, an average) is not a
    # single-span act: run the aggregation mechanism first on the whole
    # archive, and let it answer only when it actually computed a value.
    # Counts are not in this arm - a count is also how an update question
    # ("how many Korean restaurants have I tried") is phrased, and the
    # ordinary reader is the better judge of a state count.
    if aggregate_intent(q):
        unit, op, _head = demand(q)
        if unit != "count" and op in ("sum", "diff", "avg", "min", "max"):
            agg = aggregate_answer(q, _archive_turns(ctx) or turns)
            if agg:
                return ("answer", agg, ("", ""))
    syn = _synthesis_attempt(q, ctx, turns, stage="override")
    if syn:
        return ("answer", syn, ("", ""))
    # A recall/follow-up question points at an earlier user->assistant
    # exchange.  Read the exchange index before the turn reader: the
    # answer it names can sit in the paired assistant turn rather than in
    # whatever turn retrieval happened to rank first.
    try:
        from . import dialogue_recall as _dr
    except ImportError:
        try:
            import dialogue_recall as _dr
        except ImportError:
            _dr = None
    if _dr is not None:
        dr = _dr.recall_answer(q, turns, ctx)
        if dr:
            return dr
    r = _answer_from_turns(q, turns, terms, ctx, whole)
    if r[0] == "answer":
        return r
    if aggregate_intent(q):
        agg = aggregate_answer(q, _archive_turns(ctx) or turns)
        if agg:
            return ("answer", agg, ("", ""))
    # The turn reader had nothing to say. The structured sidecar may still
    # know: it holds every dated statement of the archive, not only the
    # retrieved windows, so a count spread over sessions or a previous value
    # whose update was never retrieved is exactly what it can settle.
    led = (ctx or {}).get("ledger") if isinstance(ctx, dict) else None
    if led:
        la = ledger_answer(q, led)
        if la:
            return ("answer", la, ("", ""))
        # The ledger's query arms did not settle it, but its claim log still
        # holds the archive's own sentences: offer the matching ones to the
        # same reader as extra evidence. Only an actual answer replaces the
        # named abstention, so a question the claims cannot answer is
        # reported exactly as it was before.
        extra = _claim_turns(q, led, turns)
        if extra:
            again = _answer_from_turns(q, turns + extra, terms, ctx, whole)
            if again[0] == "answer":
                return again
    # Last: a typed plan is an extra chance only after every existing reader
    # and the ledger's own arms abstained, so it can never preempt a measured
    # answer. The override stage above is the one place a plan may lead, and
    # only for the plans the trust table names.
    syn = _synthesis_attempt(q, ctx, turns, stage="fallback")
    if syn:
        return ("answer", syn, ("", ""))
    return r


def _synthesis_attempt(q, ctx, turns, stage):
    """The typed-plan answer for this stage, or None.

    A synthesis failure is None, never an exception: the plan is an extra
    chance at the answer, and the ordinary reader must keep working when a
    row shape it did not expect shows up. Trace mode records the outcome on
    the context so a probe can attribute a run without changing the answer.
    """
    try:
        from . import synthesis
    except ImportError:  # loaded flat (script/test path inserts)
        try:
            import synthesis
        except ImportError:
            return None
    try:
        out = synthesis.attempt(q, ctx, turns=turns, today=CAL.today(),
                                stage=stage)
    except Exception:
        _fell_back()
        return None
    if out is None:
        return None
    if "trace" in synthesis.modes() and isinstance(ctx, dict):
        traces = ctx.setdefault("_synthesis_trace", [])
        traces.append(out.trace())
    return out.value

def _answer_from_turns(q, turns, terms, ctx=None, whole=None):
    """The general path's decision over already-retrieved turns.

    Separated from retrieval so the same decision can be measured and
    tested directly on a fixed turn list (no organ round trip).
    """
    qtype = _qtype(q)
    qdate = CAL.today()
    # A question that points at a time ("two weeks ago", "last Saturday")
    # narrows the turns to that window first: the answer is what happened
    # then, and scoring every turn on the topic alone loses it among the
    # many that mention the same thing later.
    win = _target_window(q, qdate)
    if win:
        near = [t for t in turns if _in_window(t, win[0], win[1])]
        if near:
            turns = near
    # "which did I do first, A or B" is an ordering, not a list position: an
    # ordinal followed by alternatives must not be read as "item 1" of some
    # enumerated list that merely shares a topic word.
    if len(_alternatives(q)) < 2:
        ord_pick = _ordinal_pick(q, turns, terms)
    else:
        ord_pick = None
    if ord_pick:
        return ("answer", ord_pick, ("", ""))
    cell = _table_lookup(q, whole or turns, terms)
    if cell:
        return ("answer", cell, ("", ""))
    if qtype == "choice" or re.search(
            r"\b(?:which|what)\b.*\b(?:first|last|earlier|later|before|after|older|newer)\b.*\bor\b",
            q, re.I):
        pick = _temporal_choice(q, turns, terms, qdate)
        if pick:
            return ("answer", pick, ("", ""))
    if _DUR_Q.search(q):
        # Spans composed from two stated durations (career minus current
        # tenure; booking lead time plus time since the trip) are typed
        # arithmetic on the whole log, independent of the retrieved window.
        try:
            from . import event_ledger as _EL
        except ImportError:
            import event_ledger as _EL
        for _fn in (_EL.answer_duration_difference, _EL.answer_booking_advance):
            try:
                _composed = _fn(q, whole or turns)
            except Exception:
                _fell_back()
                _composed = None
            if _composed:
                return ("answer", _composed, ("", ""))
        # A span question is arithmetic over the log: the two event dates can
        # sit in different retrieved windows, and a missing second date
        # silently falls back to the session date (two days off, or a month).
        # Read the whole archive when it is available, as the interval arm
        # already does.
        dur = _duration_answer(q, whole or turns, terms, qdate)
        if dur:
            return ("answer", dur, ("", ""))
    order = _order_events(q, turns, terms, qdate)
    if order:
        return ("answer", order, ("", ""))
    li = _list_item_answer(q, turns, terms, _speaker_target(q))
    if li:
        return ("answer", li, ("", ""))
    # Aggregation is a cross-session act: a total or a distinct-object count
    # only makes sense when the evidence really spans several documents. In
    # one session the number is stated where it is asked about, and summing
    # every amount near the topic would turn "how much was the helmet" into
    # the whole shopping trip.
    _multi = len({t.get("file") for t in turns}) >= 2
    if qtype == "money" and (_multi or re.search(
            r"\b(?:total|altogether|combined|in all)\b", q, re.I)):
        total = _sum_money(turns, terms)
        if total:
            return ("answer", total, ("", ""))
    interval = _answer_interval(q, whole or turns, qdate)
    if interval:
        return ("answer", interval, ("", ""))
    if qtype == "preference":
        pref = _preference_summary(turns, terms, qdate)
        if pref:
            return ("answer", pref, ("", ""))
    # Missing-evidence abstention: a question whose subject words are not in
    # the archive at all cannot be answered from it, and inventing the
    # nearest thing is worse than saying so. It is checked after the
    # computing mechanisms (an interval or a total can be right even when a
    # subject word is paraphrased away) and before free extraction from the
    # nearest sentence, which is exactly what invents an answer. A recall
    # question ("can you remind me what you said about X") is about the
    # assistant's own earlier words and the person paraphrases them, so an
    # absent subject is not missing evidence there.
    _freq = _archive_vocab(ctx, whole or turns)
    _vocab = set(_freq)
    _subjects = _subject_terms(q, terms, _freq)
    _recall = _speaker_target(q) == "assistant"
    # A derived/inflected form of a word the archive has ("relocation" vs
    # "relocated") is not missing evidence. A shared five-character stem is
    # the same morphological tolerance the rest of the reader applies; only
    # a subject with no such relative in the archive is absent.
    def _present(t):
        if _freq.get(t, 0):
            return True
        return len(t) >= 5 and any(
            len(s) >= 5 and t[:5] == s[:5] for s in _vocab)
    if (not _recall and any(not _present(t) for t in _subjects)):
        return ("abstain", "subject not in archive: %s"
                % ", ".join(sorted(set(terms) - _vocab)), None)
    scored, target = _ranked_sentences(turns, q, qtype, terms)
    try:
        from . import coverage_first as _cf
    except ImportError:
        import coverage_first as _cf
    if _cf.enabled("order"):
        # Every session's best sentence gets into the candidate window
        # before any session's second one; the score order inside each
        # session is kept.
        scored = _cf.order_candidates(scored)
    if target:
        # the preferred speaker's evidence is the archive's point of view;
        # fall back to the mixed list only when it has too little to read
        preferred = [x for x in scored if x[2].get("speaker") == target]
        if len(preferred) >= 3:
            scored = preferred
    if _state_question(q, qtype):
        latest = _latest_value(scored, q, qtype, terms)
        if latest:
            return ("answer", latest, ("", ""))
    best = _best_candidate(scored, q, qtype, terms)
    if best:
        # Grounding: the window that produced the value must echo at least
        # two of the question's own terms (one when it has only one). A
        # value read from a window that shares nothing but a topic word is
        # a coincidence, and a confident wrong answer is worse than "I do
        # not know" for a question the archive never answered.
        cover = len(set(_stem_seq(best[2])) & set(terms))
        if cover >= min(2, len(terms)):
            return ("answer", best[1], (best[2], best[3].get("file") or ""))
    return ("abstain", "no answer-shaped phrase in the retrieved turns", None)

_WEEKDAY_ASK = re.compile(r"\b(?:day of the week|what day|which day)\b", re.I)


def _best_candidate(scored, q, qtype, terms, limit=12):
    """The best-supported answer value among the top windows.

    Taking the first window that yields any plausible phrase answers with
    whatever the highest-scoring sentence happens to contain. The question
    knows what KIND of value it asked for, so a candidate of that kind
    outranks a topically closer one of the wrong kind, and a value carrying
    more information than the question already stated outranks a fragment
    of the question itself. Ranking the candidates instead of accepting
    the first is what lets "Where do I take yoga classes?" skip the
    "stress and anxiety" sentence and reach "Serenity Yoga".
    """
    want = _want(q)
    cands = []
    for rank, (sc, window, turn) in enumerate(scored[:limit]):
        v = _extract(window, q, qtype, terms)
        if not _plausible(v, qtype, q, terms):
            continue
        if _want(q) == "date" and not _WEEKDAY_ASK.search(q or ""):
            # the turn is dated, so a relative date is resolvable: answer
            # with the day, not with the word "yesterday"
            v = _absolute_date(v, window, turn)
        cands.append((rank, sc, v, window, turn))
    # support: a value several turns agree on is better evidence than a
    # one-off phrase, and agreement across turns (not repeated sentences in
    # one turn) is what counts.
    support = {}
    for _rank, _sc, v, _w, turn in cands:
        key = tuple(_stem_seq(v))
        support.setdefault(key, set()).add(turn.get("rank"))
    best = None
    seen = set()
    for rank, sc, v, window, turn in cands:
        key = tuple(_stem_seq(v))
        if key in seen:
            continue
        seen.add(key)
        new = len({token_stem(w) for w in re.findall(r"[a-z0-9]+", v.lower())
                   if w not in _STOP} - set(terms))
        quality = sc
        if want in _STRICT_WANTS or want in ("name", "org", "person", "place",
                                             "role"):
            quality *= 1.6 if _fits(v, want) else 0.55
        quality *= 1.0 + 0.12 * min(new, 4)
        quality *= 1.0 + 0.18 * (len(support.get(key, ())) - 1)
        quality /= 1.0 + 0.06 * rank
        if best is None or quality > best[0]:
            best = (quality, v, window, turn)
    return best

def _archive_turns(ctx):
    """Dated turns of the whole archive, or None when the context has none."""
    spans = archive_spans(ctx)
    return _turns(spans, ctx) if spans else None
