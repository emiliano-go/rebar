"""Every reply sentence, by message key, from one data catalog per language.

Code names a message (``"records.sum"``) and passes its slots; the words live in
``core_py/locales/<code>.json``. Adding a language is adding one file there:

    {"language": "xx",
     "plural_rules": [{"form": "one", "in": [1]}],
     "lowercase_common_nouns": true,
     "hour_cycle": 12,
     "forbidden": [],
     "messages": {"key": ["variant", ...],
                  "plural.key": {"one": [...], "other": [...]}}}

Grammar is data too: list joining, plural forms, number, money, date and time
patterns are messages like any other. Evidence, names and values are slots and
reach the reply verbatim.

Nothing falls back to another language: a missing catalog or key raises.

Variety comes from ``core_py.voice.choose``: the variant is seeded by the turn's
own words and rotated against the last few choices.

``say(r, key, **slots)`` returns one message; ``compose`` arranges a lead,
verbatim evidence, sources and a closing. ``check()`` (run by the tests) holds
every catalog to the same keys and slots.
"""
import contextvars
import datetime as _dt
import json
import os
import re
import string

from core_py.voice import choose

#: One ``<code>.json`` per language.
LOCALES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")
#: The catalog the other catalogs are checked against, and the reply language
#: when the deployment names none.
REFERENCE = "en"

_LANG = contextvars.ContextVar("rebar_reply_language", default="")
_CACHE = {}


def set_language(code):
    """Bind the reply language for this turn ("" returns to the default)."""
    _LANG.set(str(code or ""))


def language():
    return _LANG.get() or os.environ.get("REBAR_REPLY_LANG", "").strip() \
        or REFERENCE


def languages():
    """The language codes that have a catalog file."""
    return sorted(n[:-5] for n in os.listdir(LOCALES_DIR) if n.endswith(".json"))


def catalog(lang=None):
    """The parsed catalog for a language; raises when there is no such file."""
    path = os.path.join(LOCALES_DIR, "%s.json" % (lang or language()))
    stamp = os.stat(path).st_mtime_ns
    hit = _CACHE.get(path)
    if hit is None or hit[0] != stamp:
        with open(path, encoding="utf-8") as fh:
            hit = _CACHE[path] = (stamp, json.load(fh))
    return hit[1]


def has(key, lang=None):
    return key in catalog(lang)["messages"]


def plural_form(n, lang=None):
    """The catalog's plural category for a count, from its own rules.

    A rule is {"form": name, "in": [values or [low, high]], "mod": m,
    "not_mod": m, "not_in": [...]}; the first that holds wins, else "other".
    """
    def within(value, items):
        return any(i[0] <= value <= i[1] if isinstance(i, list) else value == i
                   for i in items)

    for rule in catalog(lang)["plural_rules"]:
        value = n % rule["mod"] if rule.get("mod") else n
        if not within(value, rule["in"]):
            continue
        if rule.get("not_in") and within(n % rule.get("not_mod", 100),
                                         rule["not_in"]):
            continue
        return rule["form"]
    return "other"


def _fields(frame):
    return {f for _, f, _, _ in string.Formatter().parse(frame) if f}


def _context(r, extra):
    r = r or {}
    context = [r.get("ask") or "", r.get("tool") or "",
               r.get("action") or "", r.get("aggregate") or "",
               r.get("query") or "", r.get("reason") or ""]
    context.extend(str(x) for x in extra if x not in (None, ""))
    return context


def say(r, key, /, _extra=(), lang=None, **slots):
    """The message ``key`` in the reply language, with every slot filled.

    ``r`` is the result dict being answered (its ``ask`` seeds the variant);
    it may be None. A plural message picks its form from the ``n`` slot.
    """
    lang = lang or language()
    options = catalog(lang)["messages"][key]
    if isinstance(options, dict):
        options = options[plural_form(int(slots["n"]), lang)]
    frame = options[0] if len(options) == 1 else choose(
        "%s:%s" % (lang, key), options, *_context(r, _extra))
    missing = sorted(_fields(frame) - set(slots))
    if missing:
        raise KeyError("message %r needs slots %s" % (key, ", ".join(missing)))
    text = frame.format(**slots)
    from core_py import attest
    if attest.ledger() is not None:
        attest.note_line(text)
    elif not _fields(frame):
        attest.note_static(text)
    return text


def variants(key, lang=None):
    """Every wording of one message (plural forms flattened)."""
    value = catalog(lang)["messages"][key]
    if isinstance(value, dict):
        value = [f for frames in value.values() for f in frames]
    return list(value)


def compose(r, lead, body="", sources="", closing=None, /, _extra=(), **slots):
    """The one place a reply over evidence is arranged.

    A lead message, then the evidence exactly as the caller passed it (quoted
    lines, computed values, citations), then the source list, then an optional
    closing message. The evidence is never edited here: an empty part is
    dropped and the rest is joined by blank lines. ``slots`` fill the lead.
    """
    parts = [say(r, lead, _extra=_extra, **slots) if lead else "",
             str(body or ""), str(sources or ""),
             say(r, closing, _extra=_extra) if closing else ""]
    return "\n\n".join(p for p in parts if p)


# --- grammar -------------------------------------------------------------

def join_words(items, kind="and", lang=None):
    """A short list in the language's own list pattern ("a, b and c")."""
    items = [str(x) for x in items if str(x)]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return say(None, "list.%s.pair" % kind, lang=lang,
                   a=items[0], b=items[1])
    head = items[0]
    for item in items[1:-1]:
        head = say(None, "list.%s.start" % kind, lang=lang, a=head, b=item)
    return say(None, "list.%s.end" % kind, lang=lang, a=head, b=items[-1])


def join_words_or(items):
    return join_words(items, "or")


def join_with(items, key):
    """Items folded through one two-slot pattern (commas, "+", semicolons)."""
    items = [str(x) for x in items]
    out = items[0] if items else ""
    for item in items[1:]:
        out = say(None, key, a=out, b=item)
    return out


def number(value, places=2):
    """A figure with the language's decimal mark."""
    return ("%.*f" % (places, float(value))).replace(
        ".", say(None, "number.decimal"))


def money(value, currency=None):
    """An amount, with its currency only when one was stated."""
    try:
        amount = number(value)
    except (TypeError, ValueError):
        return str(value)
    if not currency:
        return amount
    return say(None, "money.with_currency",
               currency=str(currency).strip().upper(), amount=amount)


def month_name(month, short=False):
    return say(None, "date.month%s.%d" % ("_short" if short else "", month))


def weekday_name(index, short=False):
    return say(None, "date.weekday%s.%d" % ("_short" if short else "", index))


def date_words(day, today):
    """A date as a person says it: "today, Sunday 27 December"."""
    slots = {"weekday": weekday_name(day.weekday()), "day": day.day,
             "month": month_name(day.month), "year": day.year}
    if day == today:
        return say(None, "date.long_today",
                   date=say(None, "date.long", **slots))
    return say(None, "date.long" if day.year == today.year
               else "date.long_year", **slots)


def time_words(value):
    """A clock time in the language's own pattern and hour cycle."""
    hour = value.hour
    if catalog()["hour_cycle"] == 12:
        hour = hour % 12 or 12
    half = "am" if value.hour < 12 else "pm"
    if value.minute:
        return say(None, "time.minute_" + half, hour=hour,
                   minute="%02d" % value.minute)
    return say(None, "time.hour_" + half, hour=hour)


def day_text(raw, today=None):
    """A stored YYYY-MM-DD in words; anything else is returned as stored."""
    text = str(raw or "").strip()
    if len(text) < 10 or text[4:5] != "-" or text[7:8] != "-":
        return text
    try:
        day = _dt.date.fromisoformat(text[:10])
    except ValueError:
        return text
    if today is None:
        import core_py.shared  # noqa: F401  (import order: shared first)
        from core_py.shared_words import base_date
        today = base_date()
    return date_words(day, today)


# --- record kinds and record sentences -------------------------------------

def plain_name(name, count=None):
    """A record kind as a person names it: "shopping" -> "shopping list".

    A kind with no catalog entry is the user's own name for it, so it is shown
    as stored (underscores turned into spaces), not translated.
    """
    key = str(name or "").strip().lower()
    if not key:
        return say(None, "kind.unnamed")
    if not has("kind." + key):
        return key.replace("_", " ")
    if key == "shopping" and count not in (None, 1):
        return say(None, "kind.shopping_many")
    # a kind named without a count is the kind in general (the plural form),
    # except the one list a person has
    n = count if count is not None else (1 if key == "shopping" else 2)
    return say(None, "kind." + key, n=n)


# Kinds whose stored names are common nouns: lower-cased inside a sentence
# (in languages that do so). Proper names keep their case.
_COMMON_KINDS = ("expenses", "shopping", "meetings", "leave")


def lower_first(text):
    """"Coffee" -> "coffee", unless the first word is an acronym or has a dot."""
    text = str(text or "")
    if not text or not catalog()["lowercase_common_nouns"]:
        return text
    first = text.split(" ", 1)[0]
    if "." in first or (len(first) > 1 and first[1:2].isupper()):
        return text
    return text[:1].lower() + text[1:]


def _cap_first(text):
    """Stored names are kept in lower case; a person reads them capitalised."""
    text = str(text or "")
    return text[:1].upper() + text[1:]


def record_sentence(r, tool, rec):
    """The sentence that says what was just saved, from the record's values."""
    rec = rec or {}
    tool = str(tool or "")
    item = str(rec.get("item") or rec.get("title") or rec.get("name") or "").strip()
    item = lower_first(item) if tool in _COMMON_KINDS else _cap_first(item)

    def more(key, sentence, **slots):
        return say(r, key, sentence=sentence, **slots)

    that = item or say(r, "record.that")
    if tool == "expenses":
        what = item or say(r, "record.expense_plain")
        if rec.get("amount") not in (None, ""):
            cur = str(rec.get("currency") or "").strip().upper()
            what = say(r, "record.expense_currency" if cur
                       else "record.expense_money",
                       item=what, money=money(rec.get("amount"), cur))
        text = say(r, "record.expense", what=what)
        # the day the expense carries, else the day it was saved
        day = day_text(rec.get("date")) or day_text(
            str(rec.get("valid_from") or "")[:10])
        if day:
            text = more("record.for_day", text, day=day)
    elif tool == "shopping":
        text = say(r, "record.shopping", item=that)
    elif tool == "contacts":
        text = say(r, "record.contact", name=that)
        phone = str(rec.get("phone") or rec.get("number") or "").strip()
        if phone:
            text = more("record.with_number", text, number=phone)
    elif tool == "meetings":
        title = item or say(r, "record.a_meeting")
        # the engine's own default title is the English word
        if title.lower().startswith("meeting ") or title.lower() == "meeting":
            title = say(r, "record.a_titled", title=title)
        who = str(rec.get("who") or "").strip()
        if who and who.lower() not in title.lower():
            title = say(r, "record.with_who", title=title, who=who)
        text = say(r, "record.meeting", title=title)
        when = day_text(rec.get("date"))
        if when:
            text = more("record.for_day", text, day=when)
        if rec.get("time"):
            text = more("record.at_time", text, time=str(rec["time"]))
    elif tool == "books":
        text = say(r, "record.book", title=that)
    elif tool == "subscriptions":
        text = say(r, "record.subscription", name=that)
        renewal = day_text(rec.get("renewal"))
        if renewal:
            text = more("record.renewing", text, day=renewal)
    elif tool == "meds":
        text = say(r, "record.med", name=that)
    elif tool == "leave":
        text = say(r, "record.leave")
        start = day_text(rec.get("start") or rec.get("from"))
        end = day_text(rec.get("end") or rec.get("to"))
        if start and end:
            text = more("record.from_to", text, start=start, end=end)
        elif start:
            text = more("record.from", text, start=start)
    else:
        text = say(r, "record.other", name=that, kind=plain_name(tool))
    return say(r, "record.end", sentence=text)


def record_change(r, tool, rec, lane):
    """Edit, delete or mark of one record, named the way it was saved."""
    rec = rec or {}
    item = str(rec.get("item") or rec.get("title") or rec.get("name") or "").strip()
    item = lower_first(item) if str(tool or "") in _COMMON_KINDS else _cap_first(item)
    return say(r, lane, what=item or say(r, "record.that"))


def which_question(names):
    """"Which one did you mean" over the candidates.

    An ISO date in a candidate's own parentheses reads as a day.
    """
    plain = []
    for name in names:
        text = str(name)
        m = re.search(r"\s*\((\d{4}-\d{2}-\d{2})\)\s*$", text)
        if m:
            text = say(None, "which.dated", name=text[:m.start()],
                       day=day_text(m.group(1)))
        plain.append(text)
    if len(plain) == 1:
        return say(None, "which.one", name=plain[0])
    return say(None, "which.many", names=join_words_or(plain))


# --- checks ------------------------------------------------------------------

def _slots_of(value):
    frames = [f for v in value.values() for f in v] \
        if isinstance(value, dict) else value
    return [frozenset(_fields(f)) for f in frames]


def check():
    """Problems across all catalogs, as a list of strings (empty when clean).

    Every catalog has every key of the reference catalog and no other, every
    variant of a key has the same slots in every language, plural messages
    carry every form the language's rules can select, and no variant holds a
    word its catalog forbids.
    """
    problems = []
    reference = catalog(REFERENCE)["messages"]
    wanted = {k: set().union(*_slots_of(v)) for k, v in reference.items()}
    for code in languages():
        data = catalog(code)
        messages = data["messages"]
        forms = {r["form"] for r in data["plural_rules"]} | {"other"}
        for key in sorted(set(reference) - set(messages)):
            problems.append("%s: missing %s" % (code, key))
        for key in sorted(set(messages) - set(reference)):
            problems.append("%s: unknown key %s" % (code, key))
        for key, value in messages.items():
            if key not in wanted:
                continue
            if isinstance(value, dict) != isinstance(reference[key], dict):
                problems.append("%s: %s: plural shape differs" % (code, key))
                continue
            if isinstance(value, dict) and forms - set(value):
                problems.append("%s: %s: missing plural forms %s"
                                % (code, key, sorted(forms - set(value))))
            slot_sets = _slots_of(value)
            if not slot_sets:
                problems.append("%s: %s: no wording" % (code, key))
            elif any(
                    s != wanted[key] for s in slot_sets):
                problems.append("%s: %s: slots differ from %s"
                                % (code, key, sorted(wanted[key])))
            for frame in (f for v in value.values() for f in v) \
                    if isinstance(value, dict) else value:
                for word in data.get("forbidden", []):
                    if re.search(r"\b%s\b" % re.escape(word), frame.lower()):
                        problems.append("%s: %s: %r in %r"
                                        % (code, key, word, frame))
    return problems
