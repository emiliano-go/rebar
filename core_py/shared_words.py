"""Word-shape banks and vocabulary helpers for the rebartools engine.

Split out of shared.py so each file stays under the size cap;
shared.py re-exports these names at its end, so existing
`from core_py.shared import ...` paths in the mixins are unchanged.
"""
import os
import re

from core_py.shared import DAY_PARTS, _MODEL_DIR, _RX_CACHE, field_named, transposed

HERE = os.path.dirname(os.path.abspath(__file__))


def possessive_tail(text):
    """The subject of the "my ..." phrase, or None when there is no phrase.

    "what is my office kitchen" asks about a kitchen, so the phrase's subject is
    its last word once the words above are taken off. That word is the one that
    has to reach a stored title, which is the rule _facts_first already applies
    to what-is questions; the query path needed it too, because a topic word the
    tool declares was enough to exempt the turn and list the whole store.

    Two shapes are not "last word" and reading them that way asked the store for
    a record it never held: an apostrophe marks the owner rather than what is
    owned ("my sister's name" is about the sister), and an aspect word names the
    part of the thing wanted rather than the thing ("my plate number" is about
    the plate). Both were measured wrong on 08/12/26, when "what is my sister's
    name" refused a fact the store was holding.
    """
    m = re.search(r"\bmy\s+([^.?!,;]+)", (text or "").lower())
    if not m:
        return None
    phrase = m.group(1)
    owns = re.search(r"([a-z0-9]+)\s*['\u2019]s?\b", phrase)
    if owns:
        return owns.group(1)
    words = [w for w in re.findall(r"[a-z0-9]+", phrase)
             if w not in TOPIC_TAIL_WORDS]
    stop = [i for i, w in enumerate(words) if w in POSSESSIVE_STOP_WORDS]
    if stop:
        words = words[:stop[0]]
    if not words:
        return None
    if len(words) > 1 and words[-1] in ASPECT_WORDS:
        return words[-2]
    return words[-1]


POSSESSIVE_STOP_WORDS = {"to", "as", "is", "are", "was", "were", "be", "equals"}


# Temporal framing that asks about an earlier value rather than naming a
# different subject. "what was my wifi before" is about the wifi; reading the
# whole phrase as the topic asked the store for a record called "before" and
# refused a fact it held. Only the frame is removed, never an ordinary word.
PAST_FRAME_RE = re.compile(
    r"\b(?:what|which)\s+(?:was|were)\b"
    r"|\bwhat\s+did\b"
    r"|\bused?\s+to\s+be\b"
    r"|\b(?:before|previously|formerly|earlier)\b", re.I)


def topic_text(text):
    """The text with past-tense framing removed, for subject extraction.

    The store keeps the window a replaced value held, so a past question is
    answered from the same record as the present one. The frame must not be
    read as the topic: possessive_tail("what was my wifi before?") is
    "before", which matches no stored title and turned every history question
    into a refusal.
    """
    return re.sub(r"\s+", " ", PAST_FRAME_RE.sub(" ", text or "")).strip()


ASPECT_WORDS = {"name", "number", "code", "address", "phone", "email", "date",
                "url", "id", "status", "price", "cost", "colour", "color",
                "size", "password", "pin", "title", "model", "brand",
                "version", "amount", "total", "count"}


TOPIC_TAIL_WORDS = {"fact", "facts", "info", "information", "record",
                    "records", "note", "notes", "detail", "details", "value"}


def qualifier_word(text):
    """The one thing a question narrows to, when it names exactly one.

    "how much did i spend on a submarine" narrows to the submarine. Words that
    shape the request rather than name a subject are skipped, because "how much
    did i spend in total" must keep answering and it restricts on nothing.
    """
    for m in QUALIFIER_Q.finditer(text or ""):
        w = m.group(1).strip().lower()
        if w in SHAPE_WORDS or w in DATE_WORDS:
            continue
        return w
    return None


def _vocabulary(spec):
    """Every word a tool says it knows: its name, nouns and keywords."""
    words = set()
    name = str((spec or {}).get("name") or "").lower()
    if name:
        words.add(name)
        words.add(name[:-1] if name.endswith("s") else name + "s")

    def walk(node):
        if isinstance(node, str):
            words.add(node.lower())
        elif isinstance(node, dict):
            for k, v in node.items():
                words.add(str(k).lower())
                walk(v)
        elif isinstance(node, (list, tuple, set)):
            for v in node:
                walk(v)

    for key in ("nouns", "keywords", "strong_keywords"):
        walk((spec or {}).get(key))
    return words


def names_the_store(word, tool, spec):
    """Whether a word is the tool's own name rather than a thing it should hold.

    "what is on my shopping list" is not a question about an unknown subject
    called shopping: it asks for that store's own records, and the name of a
    store is not something the store has to hold a row about. It was refused as
    "nothing here is about shopping", which is the one question the store exists
    to answer.

    A keyword that names a thing inside the store is different: "coffee" in the
    ledger is a row that may or may not be there, so a figure about coffee still
    requires a coffee record before it is spoken.
    """
    word = (word or "").strip().lower()
    return bool(word) and word in store_forms(tool, spec)


def subject_word(text, known):
    """The thing a question is about, when it names one this tool has not seen.

    "how much milk do i have" is about milk and has no preposition to say so.
    Nothing extracts, so the query resolves to the whole archive and the total
    of everything is spoken as the answer about milk: real rows, right
    arithmetic, a reply to a different question.

    The word cannot be a field value or a registered noun, because either would
    already have narrowed the query. So a word surviving here is a name this
    tool has never heard, and the words that shape a question rather than name a
    subject are not returned. A word one slip away from something the tool
    knows is that word: a doubled letter is a typo, not a new subject.
    """
    for tok in re.findall(r"[a-z][a-z']{2,29}", (text or "").lower()):
        if tok in SHAPING_WORDS:
            continue
        if any(_slip(tok, k) for k in SHAPING_WORDS):
            continue
        if any(_slip(tok, k) for k in known):
            continue
        return tok
    return None


def aggregate_plan(text, spec):
    """What the question asks for, as a plan the query action can run.

    None means a plain listing. Otherwise the kind is count, sum, min, max or
    group (with the declared field it groups by), or unsupported with a reason
    and the fields that would have worked. Nothing is guessed: grouping by a
    field this tool does not hold is refused, never answered with the total of
    everything under the wrong heading.
    """
    low = text or ""
    fields = spec.get("fields") or {}
    money_f = next((f for f, ty in fields.items() if ty == "money"), None)
    if COMPARE_Q.search(low):
        return {"kind": "unsupported", "reason": "comparison",
                "note": ("I can total one thing at a time. Ask for each side "
                         "on its own and I will keep them apart.")}
    grouped = GROUP_Q.search(low)
    if grouped:
        field = field_named(spec, grouped.group(1))
        if not field:
            can = sorted(f for f, ty in fields.items() if ty != "money")
            return {"kind": "unsupported", "reason": "no_field",
                    "note": ("nothing here is kept by %s. I can group by %s."
                             % (grouped.group(1), ", ".join(can) or "nothing"))}
        if field == money_f:
            return {"kind": "unsupported", "reason": "no_field",
                    "note": ("%s is the number I add up, so I cannot also "
                             "group by it." % field)}
        show = "sum"
        if AVG_Q.search(low) and money_f:
            show = "average"
        elif COUNT_Q.search(low) and not SUM_Q.search(low):
            show = "count"
        elif not money_f:
            show = "count"
        return {"kind": "group", "field": field, "show": show}
    if money_f and MAX_Q.search(low):
        return {"kind": "max"}
    if money_f and MIN_Q.search(low):
        return {"kind": "min"}
    if AVG_Q.search(low):
        if money_f:
            return {"kind": "average"}
        can = sorted(f for f, ty in fields.items() if ty != "money")
        return {"kind": "unsupported", "reason": "no_field",
                "note": ("nothing here is an amount, so there is no average "
                         "to give. I can count what is here, or break it down "
                         "by %s." % (", ".join(can) or "no field"))}
    if COUNT_Q.search(low):
        return {"kind": "count"}
    if money_f and SUM_Q.search(low):
        return {"kind": "sum"}
    if SUM_Q.search(low):
        # The question asks for money and this tool keeps none. A listing is
        # not an answer to "how much did i spend": it is a count of something
        # else wearing the question's clothes, and the contract already says
        # this tool offers no total. Say what it does hold instead.
        can = sorted(f for f, ty in fields.items() if ty != "money")
        return {"kind": "unsupported", "reason": "no_field",
                "note": ("nothing here is an amount, so there is no total to "
                         "give. I can count what is here, or break it down by "
                         "%s." % (", ".join(can) or "no field"))}
    return None


COMPARE_Q = re.compile(r"\bversus\b|\bvs\.?\b|\bcompared (?:to|with)\b", re.I)


COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b", re.I)


AVG_Q = re.compile(r"\b(?:average|mean|avg)\b", re.I)


SUM_Q = re.compile(r"\bhow much\b|\btotal\b|\bspen(?:t|d|ding)?\b|\bcost\b|"
                   r"\bworth\b", re.I)


MIN_Q = re.compile(r"\bcheapest\b|\blowest\b|\bsmallest\b|\bminimum\b|\bmin\b|"
                   r"\bthe least\b|\bfewest\b", re.I)


MAX_Q = re.compile(r"\bmost expensive\b|\bhighest\b|\bbiggest\b|\blargest\b|"
                   r"\bmaximum\b|\bmax\b|\bpriciest\b|\bthe most\b", re.I)


GROUP_Q = re.compile(r"\b(?:grouped by|group by|broken down by|breakdown by|"
                     r"by|per)\s+([a-z_]+)\b", re.I)


QUALIFIER_Q = re.compile(
    r"\b(?:on|for|about|at|from|with|regarding|under|over|in)\s+"
    r"(?:the|a|an|my|our|any|some|this|that)?\s*"
    r"([a-z][a-z']{2,30})", re.I)


SHAPE_WORDS = set("""total all everything overall whole sum count number
average mean each per piece item thing rest both neither either
the a an my me i you your it its this these those there here
much many more most less least few several some any
list show tell give""".split())


FUNCTION_WORDS = set("""
a an the this that these those my our your his her its their
i me we us you he she it they them
is are was were be been being am do does did done doing have has had
of in on at for about from with by to into over under between
and or but not no yes so if then than as just only also too very
how what which when where who whom whose why there here
much many more most less least few several some any all both each
again still ever never already yet now today
get got give given take taken took make made put set
need needs want wants should would could can will shall may might must
buy bought sell sold eat ate drink drank
use used spend spent spending pay paid cost costs
expense expenses record records entry entries log logs list lists
thing things item items amount amounts money price prices
left remaining total count number times time
last next previous past first biggest largest highest lowest
cheapest priciest smallest maximum minimum
""".split())


WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday")


def _base_week():
    """(base_date, weekday-name -> date) for relative-date resolution.

    Pinned by REBAR_BASE_DATE in the test runner for determinism; today
    in production. Derived rather than written out - a hardcoded calendar
    makes "tomorrow" a fixed past date for every real user after the
    week it was written in.
    """
    import datetime as _dt
    raw = os.environ.get("REBAR_BASE_DATE")
    base = _dt.date.fromisoformat(raw) if raw else _dt.date.today()
    monday = base - _dt.timedelta(days=base.weekday())
    week = {name: (monday + _dt.timedelta(days=i)).isoformat()
            for i, name in enumerate(WEEKDAY_NAMES)}
    week["today"] = base.isoformat()
    week["tomorrow"] = (base + _dt.timedelta(days=1)).isoformat()
    return base.isoformat(), week


BASE_DATE, WEEK = _base_week()


def base_date():
    """Today as a date (REBAR_BASE_DATE-pinned in suites), computed per
    call so a long-lived server does not freeze the calendar at import."""
    import datetime as _dt
    return _dt.date.fromisoformat(_base_week()[0])


# A subscription renews on a cadence. The registry's own phrasing for it is
# "{amount} a month", so a record that never said otherwise is monthly; a
# record that names its cadence (weekly/quarterly/yearly) rolls on that one.
# The renewal date is an anchor, not a fact that expires: an auto-renewing
# subscription shows its NEXT renewal, never the stale one it was saved with.
RENEWAL_CADENCE = {
    "weekly": ("days", 7), "every week": ("days", 7),
    "biweekly": ("days", 14), "fortnightly": ("days", 14),
    "monthly": ("months", 1), "month": ("months", 1), "a month": ("months", 1),
    "quarterly": ("months", 3), "every quarter": ("months", 3),
    "yearly": ("months", 12), "annual": ("months", 12),
    "annually": ("months", 12), "year": ("months", 12), "a year": ("months", 12),
}


def _add_months(day, months):
    """The same day-of-month `months` later, clamped to the short month."""
    import calendar
    month = day.month - 1 + months
    year = day.year + month // 12
    month = month % 12 + 1
    return day.replace(year=year, month=month,
                       day=min(day.day, calendar.monthrange(year, month)[1]))


def next_renewal(raw, cadence=None, today=None):
    """The next occurrence of a renewal date on or after `today`.

    Returns the input unchanged when it cannot be read as a date: an answer
    must never invent a date out of a malformed one.
    """
    import datetime as _dt
    s = str(raw or "").strip()
    try:
        day = _dt.date.fromisoformat(s[:10])
    except ValueError:
        return raw
    today = today or base_date()
    kind, size = RENEWAL_CADENCE.get(str(cadence or "").strip().lower(),
                                    ("months", 1))
    # bounded: a weekly cadence from an old date is many steps, not endless
    for _ in range(20000):
        if day >= today:
            return day.isoformat()
        if kind == "days":
            day = day + _dt.timedelta(days=size)
        else:
            day = _add_months(day, size)
    return raw


DATE_WORDS = set(WEEK) | set(DAY_PARTS) | {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "yesterday", "week", "month", "year", "day", "night", "noon",
    "weekend", "time", "now", "then"}


SHAPING_WORDS = (SHAPE_WORDS | DATE_WORDS | FUNCTION_WORDS
                 | {"compared", "versus", "vs"})


def _slip(a, b):
    """Whether two words are one or two typos apart, which a reader tolerates.

    "meetinggs" is meetings, and a question is not about an unknown thing
    because of a doubled letter.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return False
    limit = 1 if lb < 6 else 2
    # Banded, early-abandoning Levenshtein: only cells within `limit` of the
    # diagonal can end under the threshold, and a row whose minimum already
    # exceeds it can never come back down (each row's values are bounded below
    # by the previous row's minimum). The full table was paid per candidate
    # word on every turn; a transposition is still checked, since it is
    # accepted independently of the edit distance.
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        lo = max(1, i - limit)
        hi = min(lb, i + limit)
        cur = [limit + 1] * (lb + 1)
        cur[0] = i
        best = i
        for j in range(lo, hi + 1):
            v = min(prev[j] + 1, cur[j - 1] + 1,
                    prev[j - 1] + (ca != b[j - 1]))
            cur[j] = v
            if v < best:
                best = v
        if best > limit:
            return transposed(a, b)
        prev = cur
    return prev[lb] <= limit or transposed(a, b)


def store_forms(tool, spec):
    """The words that name a store rather than a thing it holds."""
    forms = set()
    name = str((spec or {}).get("name") or tool or "").strip().lower()
    if name:
        forms.add(name)
        forms.add(name[:-1] if name.endswith("s") else name + "s")
    forms.update(re.findall(r"[a-z]+",
                            str((spec or {}).get("label") or "").lower()))
    archive = str((spec or {}).get("archive") or "").strip().lower()
    if archive.endswith(".json"):
        forms.add(archive[:-5])
    return {f for f in forms if f}


def misspells_the_store(word, tool, spec):
    """Whether a word is the store's own name with a slip in it.

    "what is on my shoping list" narrows to "shoping", which is not the store's
    name, so the word became a subject the store could not find and the store
    refused the one question it exists to answer. A name typed with a doubled
    letter is still the name, and the tolerance is the one the subject reader
    already applies to "meetinggs". Reading it costs nothing to check either:
    naming the store means no row has to exist, so a wrong reading here cannot
    put a record in an answer.
    """
    w = (word or "").strip().lower()
    if not w:
        return False
    return any(f != w and _slip(w, f) for f in store_forms(tool, spec))





def _kw_rx(k):
    """The word-boundary matcher for one keyword, compiled once per keyword."""
    rx = _RX_CACHE.get("\x00" + k)
    if rx is None:
        rx = re.compile(r"\b%s\b" % re.escape(k))
        _RX_CACHE["\x00" + k] = rx
    return rx


def _name_forms(name):
    """The ways a sentence says a tool's own name: itself and its plural.

    A name is the strongest thing a turn can say about where its answer lives,
    so routing reads it directly instead of trusting each spec to have listed
    it. A spec that forgot its own name is how "how many books do i have"
    reached no tool at all while "how much did i spend in my ledger" answered
    from expenses: the topic word matched, the name did not.
    """
    low = str(name or "").strip().lower()
    if not low:
        return ()
    if not re.fullmatch(r"[a-z0-9]+", low):
        parts = [w for w in re.split(r"[^a-z0-9]+", low) if w]
        if not parts:
            return ()
        low = parts[-1]
    forms = [low, low[:-1] if low.endswith("s") else low + "s"]
    return tuple(f for f in dict.fromkeys(forms) if f)


# Connectors that stay inside a proper name ("A Twist in the Tale",
# "The children of Niobe", "Van der Berg").
CAP_CONNECTORS = ("of", "in", "the", "and", "de", "van", "der", "da", "du",
                  "for", "on", "at", "to", "la", "le")
_CAP_RUN = re.compile(
    r"[A-Z][\w.'&:/-]*"
    r"(?:(?:\s+(?:%s))*\s+[A-Z][\w.'&:/-]*)*"
    % "|".join(CAP_CONNECTORS))


def cap_run(text):
    """The full capitalized name at the start of `text`, connectors kept.

    A value span that stops at the first stop word turns "A Twist in the
    Tale" into "Twist": the words the stop list calls grammar are part of
    the name here. Only a run that starts with a capital is extended, so a
    lowercase phrase keeps its old boundary.
    """
    m = _CAP_RUN.match(text or "")
    return m.group(0).strip() if m else ""


ON_HAND_Q = re.compile(
    r"(?:how (?:much|many)\b[^?]{0,40}\b(?:do|does) i have"
    r"|how (?:much|many)\b[^?]{0,40}\bis left"
    r"|how (?:much|many)\b[^?]{0,40}\bare left"
    r"|what (?:do|have) i (?:got|have)(?: left| remaining| in stock"
    r"| in the \w+)?"
    r"|(?:do|have) i (?:got|have) (?:any )?[^?]{2,40} left)",
    re.I)


NOT_ON_HAND_WORDS = re.compile(
    r"\b(?:spend|spent|spending|pay|paid|cost|costs|buy|bought|purchase"
    r"|order|add|put|need|needed|should|want|delete|remove|change)\b", re.I)


def asks_on_hand(text):
    """Whether a question asks what is on hand, not what to buy or what was spent.

    "how much milk do i have" and "how much milk is left" are questions about a
    fridge. A sentence carrying a purchase, a spend or a change is not one of
    these, because those words say which of the three it is about.
    """
    low = (text or "").lower()
    if not ON_HAND_Q.search(low):
        return False
    return not NOT_ON_HAND_WORDS.search(low)


def declares_stock(spec):
    """Whether a tool says it tracks what the owner has on hand.

    No tool in this registry declares it. The key exists so a stock connector
    declares itself instead of being inferred from a noun it shares with the
    shopping list, which is how "how much milk do i have" came to be answered
    with a spending total.
    """
    return bool((spec or {}).get("stock"))




PARENT = os.path.dirname(_MODEL_DIR) if _MODEL_DIR else os.path.dirname(HERE)  # noqa: F821


_CORRECTION_SOFT = re.compile(
    r"^\s*(?:actually|sorry|correction|wrong|no,?\s+wait|wait,?\s+no)"
    r"\b\s*[,.:;]?\s*(?=\S)",
    re.IGNORECASE)


_CORRECTION_NO = re.compile(
    r"^\s*(?:no|nope)\b\s*[,.:;]\s*(?=\S)", re.IGNORECASE)


_CORRECTION_NO_MINE = re.compile(
    r"^\s*(?:no|nope)\s+(?=(?:my|our)\b)", re.IGNORECASE)


# A correction can also trail the sentence it corrects ("i spent 5 on
# coffee, actually 6"). Only a marker that introduces a bare figure rewrites
# the sentence: "no, add milk instead" is a new request and "actually 2
# coffees" changes how many, not how much, so both stay whole for routing.
_CORRECTION_TAIL = re.compile(
    r"[,;]\s*(?:actually|correction|sorry|no|nope)\b[,\s]*",
    re.IGNORECASE)
_TAIL_FIGURE = re.compile(
    r"([-+]?\d[\d.,/:]*)(\s*(?:dollars?|bucks|euros?|pounds?|yen|reais?"
    r"|pesos?))?\s*$", re.IGNORECASE)
_FIGURE_TOKEN = re.compile(r"(?<![\w.])[-+]?\d[\d.,/:]*(?![\w])")


# A correction marker with nothing behind it ("... to my note actually...")
# is not a subject: the noun scan used to take the orphan marker as the name
# of the record. Only a trailing marker is dropped, and only when something
# precedes it.
_CORRECTION_DANGLING = re.compile(
    r"[,;]?\s*(?:actually|correction|no,?\s+wait|wait,?\s+no)\s*"
    r"[.?!]*\s*$", re.IGNORECASE)


# Inline code formatting is decoration, not part of a name: "add `milk` and
# `eggs`" used to store an item literally starting with a backtick and to read
# the worn word as a unit. Only a single-line span is unwrapped; a fenced
# block stays a code block.
_CODE_SPAN = re.compile(r"`([^`\n]{1,200})`")


def _apply_tail_correction(text):
    """Replace the last figure with the figure a trailing correction states.

    "i spent 5 on coffee, actually 6" is one statement with one corrected
    number; reading it as two requests stored a second coffee at the OLD
    price. The rewrite is deliberately narrow: the tail must be a figure
    (with at most a currency word), so a correction that introduces a new
    subject or a new request is left for the router.
    """
    last = None
    for last in _CORRECTION_TAIL.finditer(text):
        pass
    if last is None:
        return text
    prefix, tail = text[:last.start()], text[last.end():].strip()
    m = _TAIL_FIGURE.match(tail)
    if not m or not prefix.strip():
        return text
    figures = list(_FIGURE_TOKEN.finditer(prefix))
    if not figures:
        return text
    old = figures[-1]
    return (prefix[:old.start()] + m.group(1) + (m.group(2) or "")
            + prefix[old.end():])


def corrected_statement(text):
    """The sentence a correction is about, with the marker announcing it gone.

    Only the marker goes, and only when something is behind it. A bare "no" is a
    decline or an answer to a question rather than a statement, and "no thanks"
    is neither, so both come back unchanged and every path downstream behaves
    exactly as it did before. A trailing marker is handled the other way
    round: the figure it states replaces the one it corrects.
    """
    if not text:
        return text
    text = _CODE_SPAN.sub(r"\1", text)
    text = _apply_tail_correction(text)
    stripped = _CORRECTION_DANGLING.sub("", text)
    if stripped.strip():
        text = stripped
    for rx in (_CORRECTION_SOFT, _CORRECTION_NO, _CORRECTION_NO_MINE):
        m = rx.match(text)
        if not m:
            continue
        rest = text[m.end():].strip()
        if len(rest.split()) >= 2:
            return rest
    return text


__all__ = ['ASPECT_WORDS', 'BASE_DATE', 'COMPARE_Q', 'COUNT_Q', 'DATE_WORDS', 'FUNCTION_WORDS', 'GROUP_Q', 'MAX_Q', 'MIN_Q', 'NOT_ON_HAND_WORDS', 'ON_HAND_Q', 'PARENT', 'POSSESSIVE_STOP_WORDS', 'QUALIFIER_Q', 'SHAPE_WORDS', 'SHAPING_WORDS', 'SUM_Q', 'TOPIC_TAIL_WORDS', 'WEEK', '_CORRECTION_NO', '_CORRECTION_NO_MINE', '_CORRECTION_SOFT', '_base_week', '_kw_rx', '_name_forms', '_slip', '_vocabulary', 'aggregate_plan', 'asks_on_hand', 'corrected_statement', 'declares_stock', 'misspells_the_store', 'names_the_store', 'possessive_tail', 'qualifier_word', 'store_forms', 'subject_word']


# Confirm/decline vocabularies and plan-command shapes, shared by the
# gates (system/handle_gates) and routing (system/routing) with the
# docs/plan capabilities (tools/) that also read them. They live here
# so the core never imports a capability module for a word set.
DOCS_YES = {"yes", "yeah", "yep", "yes please", "sure", "ok", "okay",
            "go ahead", "go on", "go for it", "do it", "please do",
            "tell me", "show me", "sounds good", "interested", "why not"}
# Replies that accept a pending web offer. Only read while an offer is stored
# (handle_gates._web_offer_gate); outside an offer "web" is just a word.
WEB_OFFER_YES = {"web", "search it", "look it up", "search online",
                 "search the web", "search the web for it", "look online"}
DOCS_NO = {"no", "nope", "nah", "not now", "skip", "later", "pass",
           "decline", "deny", "reject", "dismiss"}
COND_TAIL_RE = re.compile(r"\b(?:is|are|was|were)\s+(.+)$", re.IGNORECASE)
COND_STOP = {"the", "my", "a", "an", "on", "at", "in", "to", "of", "not"}
PLAN_CMD = {"plan status", "whats the plan", "what is the plan",
            "status of the plan", "cancel the plan", "drop the plan",
            "skip this step", "skip the step", "skip it",
            "continue the plan", "continue", "go on with the plan"}
