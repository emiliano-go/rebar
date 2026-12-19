"""Typed extraction and resolution (ToolCtl mixin)."""
import functools
import math
import re

from core_py.shared import (DAY_PARTS, NUM_WORDS, RE_FIGURE, RE_ISO, RE_MONEY, RE_TIME, _one_slip,
                     RE_MONEY_BARE, RE_PERSON, RE_PERSON_ANY, RE_PLACE,
                     STATED_MONTHS, STATED_SINCE_RE, _NOT_A_PERSON, _noun_rx,
                     possessive_tail, figure_value, _FIGURE_RX, registry_vocabulary,
                     state_word_index, WEEKDAY_NAMES, topic_text, RE_FIGURE_SCI,
                     number_value)
from core_py.extraction_roles import currency_value, role_value
from core_py.shared_words import cap_run, DATE_WORDS, WEEK
from core_py import temporal
from core_py.extraction_values import (named_fill, _NUMBER_RX,
                                       _number_of, _measure_at,
                                       _target_unit, _unit_factor,
                                       word_number, percent_adjust,
                                       date_value_fill, _WORD_NUM_START,
                                       list_chunks)
from core_py.extraction_bind import bind_missing

# A bare figure read as an amount keeps its decimals: RE_NUM stops at the
# point, so "12.99" was read as "99" and a subscription or an invoice was
# stored at a hundredth of its price. The lookarounds keep a match from
# starting inside a longer number or after a decimal point.
_AMOUNT = re.compile("(%s)" % RE_FIGURE)

# Word runs of a title, and the tokenized title itself: _named_by_title asks
# the same stored titles on every turn, so the split is memoized by the exact
# title string (a pure function of it) instead of re-running the regex over
# every record of the store each time.
_ALNUM_RX = re.compile(r"[a-z0-9]+")


@functools.lru_cache(maxsize=8192)
def _title_tokens(title):
    return frozenset(_ALNUM_RX.findall(title))

_VALUE_STOP = (
    "and|or|with|without|where|when|while|for|given|using|of|in|on|at|to|"
    "from|by|that|which|who|whose|as|during|within|over|under|between|"
    "through|about|per|than|if|into|onto|upon|is|are|equals")
_VALUE_STOP_START = set(_VALUE_STOP.split("|"))
_UNIT_RE = re.compile(
    r"\b(inches?|centimeters?|centimetres?|millimeters?|millimetres?|"
    r"meters?|metres?|kilometers?|kilometres?|miles?|"
    r"feet|foot|ft|cm|mm|km|kg|kilograms?|grams?|grammes?|pounds?|lbs?|"
    r"units?|dozens?|"
    r"celsius|fahrenheit|kelvin|joules?|liters?|litres?|milliliters?|"
    r"millilitres?|ml|cl|dl|g|gr|oz|ounces?|cups?|pints?|quarts?|"
    r"gallons?|tablespoons?|tbsp|teaspoons?|tsp|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|degrees?)\b",
    re.I)
_ALIAS_STOP = {
    "this", "that", "which", "with", "from", "into", "over", "under",
    "given", "used", "value", "values", "number", "numbers", "object",
    "total", "input", "output", "result", "results", "string", "integer",
    "float", "boolean", "array", "time", "duration", "amount", "count",
    "default", "optional", "parameter", "specified", "represented", "the",
    "and", "for", "are", "was", "were", "has", "have", "its", "their",
}


def parse_time(t):
    t = t.strip().lower().replace(".", "")
    if t == "noon":
        return "12:00"
    if t == "midnight":
        return "00:00"
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", t)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or "00"), m.group(3)
    if not 0 <= mi <= 59:
        return None
    if ap:
        if not 1 <= h <= 12:
            return None
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
    elif not 0 <= h <= 23:
        return None
    return "%02d:%02d" % (h, mi)








class ExtractionMixin:
    def ex_date(self, text):
        m = RE_ISO.search(text)
        if m:
            try:
                import datetime as _dt
                return _dt.date.fromisoformat(m.group(1)).isoformat()
            except ValueError:
                return None
        # numeric dd/mm/yy (project convention, day-first) - previously
        # silently dropped, leaving dateless meeting records
        m2 = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\b", text)
        if m2:
            dd, mm, yy = (int(m2.group(1)), int(m2.group(2)),
                          int(m2.group(3)))
            yy += 2000 if yy < 100 else 0
            import datetime as _dt
            # day-first, unless that day does not exist (12/24/2026)
            try:
                return _dt.date(yy, mm, dd).isoformat()
            except ValueError:
                try:
                    return _dt.date(yy, dd, mm).isoformat()
                except ValueError:
                    return None
        # a year-first numeric date is unambiguous: 2022/08/16
        m4 = re.search(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text)
        if m4:
            import datetime as _dt
            try:
                return _dt.date(int(m4.group(1)), int(m4.group(2)),
                                int(m4.group(3))).isoformat()
            except ValueError:
                return None
        low = text.lower()
        # month-name dates, the way people write them: "March 11, 2022",
        # "April 4th", "11 March 2022". A missing year is the current one.
        from core_py.shared_words import base_date
        base = base_date()
        import datetime as _dt
        mon = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may"
               r"|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?"
               r"|nov(?:ember)?|dec(?:ember)?)")
        md = re.search(r"\b%s\.?\s*(\d{1,2})(?:st|nd|rd|th)?(?!\d)"
                       r"(?:,?\s*(\d{4}))?" % mon, low)
        ym = re.search(r"\b(\d{4})\s+%s\.?\s*(\d{1,2})(?:st|nd|rd|th)?"
                       % mon, low)
        if ym:
            mm = STATED_MONTHS.get(ym.group(2)[:3])
            if mm:
                try:
                    return _dt.date(int(ym.group(1)), mm,
                                    int(ym.group(3))).isoformat()
                except ValueError:
                    pass
        if md:
            mm = STATED_MONTHS.get(md.group(1)[:3])
            if mm:
                try:
                    return _dt.date(int(md.group(3) or base.year), mm,
                                    int(md.group(2))).isoformat()
                except ValueError:
                    pass
        dm = re.search(r"\b(\d{1,2})(?!\d)(?:st|nd|rd|th)?\s+%s\.?"
                       r"(?:,?\s*(\d{4}))?" % mon, low)
        if dm:
            mm = STATED_MONTHS.get(dm.group(2)[:3])
            if mm:
                try:
                    return _dt.date(int(dm.group(3) or base.year), mm,
                                    int(dm.group(1))).isoformat()
                except ValueError:
                    pass
        # composed expressions before the week table: "day after tomorrow"
        # contains "tomorrow", and the table would answer it as tomorrow -
        # one day early, from two answers that are each right alone. The
        # temporal reader owns the ordering rule (see core_py/temporal.py).
        from core_py.shared_words import base_date as _today
        _got = temporal.parse(text, base=_today())
        if _got:
            if _got.get("kind") == "day":
                return _got["date"]
            if _got.get("kind") == "range":
                return _got["start"]
        # per-call week: the import-time WEEK goes stale after midnight
        # in a long-lived server (and ignores a later REBAR_BASE_DATE)
        from core_py.shared_words import _base_week
        base, week = base_date(), _base_week()[1]
        m_next = re.search(r"\bnext\s+(%s)\b" % "|".join(WEEKDAY_NAMES), low)
        if m_next:
            import datetime as _dt
            delta = (WEEKDAY_NAMES.index(m_next.group(1)) - base.weekday()) % 7
            if delta == 0:
                delta = 7
            return (base + _dt.timedelta(days=delta)).isoformat()
        for w, d in week.items():
            if re.search(r"\b%s\b" % w, low):
                return d
        # a slipped weekday ("frday", "fridday") is still that day when
        # exactly one weekday name is one edit away
        for tok in re.findall(r"[a-z]+", low):
            if len(tok) >= 4:
                near = [w for w in WEEKDAY_NAMES if w in week
                        and self._edit_le(tok, w, 1)]
                if len(near) == 1:
                    return week[near[0]]
        return None

    def ex_date_range(self, text):
        """The span a sentence states, as (start, end), or None.

        A span is not a day with a longer name: "which meetings do I have
        between Monday and Wednesday" asks about three days, and answering
        with Monday alone silently drops the rest. The caller filters with
        the pair; ex_date still returns the first day for a create, where a
        record has one date.
        """
        from core_py.shared_words import base_date
        got = temporal.parse(text, base=base_date())
        if got and got.get("kind") == "range":
            return got["start"], got["end"]
        return None

    def stated_since(self, text):
        """The instant a stated fact began, when the sentence says when.

        "I have lived in Montevideo since 2019" is not a fact about this
        afternoon: it was true in 2019 and still is. Every fact the owner taught
        was dated from the moment they taught it, so a question about what was
        believed in 2020 answered that nothing was, about a sentence that said
        2019 in it.

        The period's first day is the instant, and that is the safe edge rather
        than a precise claim: something true "since 2019" is true at any moment
        of 2019, and dating it to the end of the year would make a question about
        the middle of it miss a fact that was already true.
        """
        m = STATED_SINCE_RE.search((text or "").lower())
        if not m:
            return None
        year = int(m.group(2))
        if not 1900 <= year <= 2100:
            return None
        month = STATED_MONTHS.get((m.group(1) or "")[:3], 1)
        return "%04d-%02d-01T00:00:00.000000" % (year, month)

    def ex_time(self, text):
        m = RE_TIME.search(text.lower())
        if m:
            return parse_time(m.group(1))
        return None

    def ex_dates_all(self, text):
        """Every date the sentence states, in the order it states them.

        ex_date answers "which date is this about" and stops at the first;
        a request that lists days ("Monday and Wednesday") has more than
        one, and dropping the rest silently wrote a record for the first
        only. Comma-years are protected first so "March 11, 2022" is not
        read as "March 11" plus a stray "2022".
        """
        text = re.sub(r"(?<=\d),(?=\s*\d{4}\b)", "", text or "")
        out = []
        for chunk in list_chunks(text):
            # "from July 10 to July 20" is two dates in one breath: "to"
            # separates the ends of a range, not only list items
            for part in re.split(r"\bto\b", chunk):
                d = self.ex_date(part)
                if d and not re.search(r"\b(?:19|20)\d{2}\b", part) \
                        and out:
                    # a range's second end inherits the first one's year
                    d = self.ex_date(part + " " + out[-1][:4]) or d
                if d and d not in out:
                    out.append(d)
        return out

    def ex_times_all(self, text):
        """Every time the sentence states, in order, with am/pm carried on.

        "at 10am and 11" means 10:00 and 11:00: the second entry is a bare
        hour and inherits the marker the first one stated. A bare hour with
        no marker anywhere is left unread rather than guessed - 9 could be
        morning or evening, and a wrong meeting is worse than a question.
        """
        out = []
        marker = None
        for chunk in list_chunks(text):
            low = chunk.lower()
            m = RE_TIME.search(low)
            if m:
                got = parse_time(m.group(1))
                if got and got not in out:
                    out.append(got)
                ap = re.search(r"\b(am|pm)\b", low)
                if ap:
                    marker = ap.group(1)
                continue
            # A bare hour is read only where the sentence already framed it:
            # "at 10", or the "11" of "at 10 and 11". A number inside an
            # item ("3 bottles of milk") is not a time.
            bare = re.search(r"\bat\s+(\d{1,2})(?::(\d{2}))?\b", low)
            if not bare and out:
                bare = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?\s*$", low)
            if not bare:
                continue
            h, mi = int(bare.group(1)), int(bare.group(2) or 0)
            if not (1 <= h <= 23 and 0 <= mi <= 59):
                continue
            if marker:
                if h <= 12:
                    if marker == "pm" and h < 12:
                        h += 12
                    elif marker == "am" and h == 12:
                        h = 0
            elif out and h < 12 and int(out[-1][:2]) >= 13:
                h += 12   # "at 10pm and 11" keeps the evening
            got = "%02d:%02d" % (h, mi)
            if got not in out:
                out.append(got)
        return out

    def ex_money(self, text):
        m = RE_MONEY.search(text.lower())
        if m:
            return figure_value(m.group(1) or m.group(2))
        # word amounts ("twenty five dollars", "twelve euros"): a number word
        # followed by a currency word. The currency vocabulary decides what
        # counts, not a list of one or two names, and a word that is also a
        # unit of mass stays a measurement ("five pounds of apples").
        from core_py.currency_words import currency_code
        low = text.lower()
        mass = {"pound", "pounds", "real", "reals"}
        tens = ("twenty thirty forty fifty sixty seventy eighty ninety"
                .split())
        units = "one two three four five six seven eight nine".split()
        small = ("one two three four five six seven eight nine ten eleven "
                 "twelve thirteen fourteen fifteen sixteen seventeen "
                 "eighteen nineteen").split()
        forms = (
            (r"\b(%s)(?:[-\s]+(%s))?\s+([a-z]+)\b" % (
                "|".join(tens), "|".join(units)),
             lambda mm: NUM_WORDS[mm.group(1)]
             + NUM_WORDS.get(mm.group(2) or "", 0)),
            (r"\b(%s)\s+([a-z]+)\b" % "|".join(small),
             lambda mm: NUM_WORDS[mm.group(1)]),
        )
        for rx, amount in forms:
            for mm in re.finditer(rx, low):
                word = mm.group(mm.lastindex)
                if word in mass or not currency_code(word):
                    continue
                return float(amount(mm))
        return None

    def _known_persons(self):
        known = []
        # Which fields hold a person is the tool's own declaration
        # (`person_fields` in its registry entry), never this engine's guess:
        # a new tool that records people joins the snap set by adding one
        # key to its spec, not by editing this loop.
        for tool, spec in (getattr(self, "tools", None) or {}).items():
            person_fields = (spec or {}).get("person_fields") or ()
            if not person_fields:
                continue
            try:
                recs = self._load(tool) or []
            except Exception:
                continue
            for rec in recs:
                for k in person_fields:
                    v = rec.get(k)
                    if isinstance(v, str) and v.strip() and v not in known:
                        known.append(v.strip())
        return known

    def _snap_person(self, name):
        # ALL-CAPS typing is shouting, not a new casing of the name.
        if name.isupper() and len(name) > 1:
            name = re.sub(r"[A-Z]+(?:-[A-Z]+)*",
                          lambda m: "-".join(p.capitalize()
                                             for p in m.group(0).split("-")),
                          name)
        known = self._known_persons()
        for k in known:
            if k.lower() == name.lower():
                return k
        snapped = self._fuzzy_unique(name, known) if known else None
        return snapped or name

    def _person_clean(self, name):
        """Drop grammar and dates that a capitalised multi-word match picked up.

        "with Ana Monday" names Ana, not a person called "Ana Monday"; the
        anchor regex keeps capitalized words together, and this is where a
        word that is a date or a stop word ends the name.
        """
        out = []
        for word in str(name).split():
            low = word.lower()
            if low in DATE_WORDS or low in WEEK or low in _NOT_A_PERSON:
                break
            out.append(word)
        return " ".join(out)

    def ex_person(self, text):
        names = self._person_names(text)
        return self._snap_person(names[0]) if names else None

    def ex_person_all(self, text):
        """Every person named in the request: the 'with X' anchor plus any
        'and Y' / ', Y' continuations. Multi-person questions are conditions
        that must ALL hold ('with Nina and Leo' is a joint meeting)."""
        return self._person_names(text)

    def _person_names(self, text):
        """People named after the 'with' anchor, in the case they were typed.

        A capital is tried first, because it is the product's oldest signal that
        a token is a name. It is not the only signal, and treating it as the
        only one cost the person their own words: `schedule a meeting with isla`
        matched nothing, so `who` stayed empty and the meeting was written for
        nobody - a record that answers a narrower request than the one made, in
        silence. The anchor is what says the next token is who the meeting is
        with, so a lower-case token counts unless it is one of the words that
        never names a person.
        """
        names = []
        m = RE_PERSON.search(text)
        if m:
            names.append(self._person_clean(m.group(1)))
            rest = text[m.end():]
        else:
            # a slipped anchor ("withh Leo", "wih Marco") still names the
            # person after it: one edit from "with" before a capitalised
            # name that is not an ordinary word.
            fm = None
            for cand in re.finditer(r"\b([A-Za-z]{2,6})\s+"
                                    r"([A-ZÀ-ÖØ-Þ][^\W\d_]+)", text):
                if cand.group(1).lower() != "with" \
                        and self._edit_le(cand.group(1).lower(), "with", 1) \
                        and cand.group(2).lower() not in _NOT_A_PERSON:
                    fm = cand
                    break
            if fm:
                names.append(fm.group(2))
                rest = text[fm.end():]
                m = fm
            else:
                m = RE_PERSON_ANY.search(text)
                if not m or m.group(1).lower() in _NOT_A_PERSON:
                    return names
                names.append(m.group(1))
                rest = text[m.end():]
        # Continuations are scanned through the rest of the sentence, not
        # only at its start: "with Ana on Monday and Pablo on Wednesday"
        # names Pablo after a date, and stopping at the first non-name token
        # dropped him from the record and from every later answer about it.
        # A word that reads as a date is never a person here, however it is
        # capitalised ("and Wednesday").
        while rest:
            m2 = re.search(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
                           r"([^\W\d_]{2,})", rest)
            if not m2:
                break
            word = m2.group(1)
            rest = rest[m2.end():]
            if word.lower() in DATE_WORDS or word.lower() in WEEK \
                    or word.lower() in _NOT_A_PERSON:
                continue
            # A continuation is a name when it is capitalised or already known;
            # a lower-case word after "and" is far more often a second item
            # ("with Ana and milk") than a person.
            known = {k.lower() for k in self._known_persons()}
            if word[:1].isupper() or word.lower() in known:
                names.append(word)
        return [self._snap_person(n) for n in names]

    def ex_place(self, text):
        m = RE_PLACE.search(text)
        if not m:
            return None
        p = (m.group(1) or m.group(2)).strip()
        for stop in (" on ", " at ", " with ", " to ", " for ", " from "):
            p = p.split(stop)[0].strip()
        rm = re.match(r"room\s+([a-z])$", p.lower())
        if rm:
            p = "Room %s" % rm.group(1).upper()
        return p

    def ex_number(self, text):
        # the figure, not its first integer: "2.5" is two and a half
        m = _NUMBER_RX.search(text) or _FIGURE_RX.search(text)
        if m:
            v = _number_of(m)
            if v is None:
                v = figure_value(m.group(0))
                v = int(v) if v.is_integer() else v
            return v
        return None

    def ex_boolean(self, text, spec=None):
        low = text.lower()
        # a slipped state word ("bouhgt", "biught") is still the state:
        # one edit counts, negated or not, unless the registry knows the
        # word ("Dune" is a book, not "done"); see state_word_index
        toks = re.findall(r"[a-z']+", low)
        hits = state_word_index(toks, registry_vocabulary(self.tools),
                                self._edit_le)
        if not hits:
            return None
        for i in hits:
            window = toks[max(0, i - 4):i]
            if any(n in window for n in ("not", "never", "no", "n't")) \
                    or "no longer" in low:
                return False
        return True

    def ex_value(self, text):
        # the fact's content: the text after the copula. The pattern runs on
        # the original casing so values keep names capitalized.
        # questions are not teachings: "what is my sister" must not extract
        # "my sister" as a value (it would AND-filter the answer out)
        if re.match(r"\s*(what|who|when|where|why|how|which)\b",
                    text, re.IGNORECASE):
            return None
        m = re.search(r"\b(?:is|are|was|were)\s+(.+)$", text, re.IGNORECASE)
        if not m:
            return None
        v = m.group(1).strip().strip(".,;:!?")
        # trailing politeness is not part of the taught value
        v = re.sub(r"[,\s]*(?:please|thanks|thank you|for me"
                   r"|when you get a chance|when you can|when possible"
                   r"|if you don't mind|if you dont mind)\s*$", "", v,
                   flags=re.IGNORECASE).strip()
        # A tail that asks for the remembering is an instruction, not the
        # thing remembered: "my sister is Maria, remember that" taught the
        # value "Maria, remember that", and a later lookup of Maria missed.
        v = re.sub(r"[,\s]+(?:remember (?:that|it)|note that"
                   r"|keep (?:that|it) in mind|save (?:that|it))\s*$", "",
                   v, flags=re.IGNORECASE).strip()
        return v or None

    def ex_source(self, text):
        # provenance for user-taught facts: this path only ever records
        # what the user personally stated
        return "user"

    def _fuzzy_unique(self, word, vocab):
        """The one vocab entry within edit 1 (else edit 2) of word, or None
        when zero or several qualify - a slip snaps only when it names
        exactly one known thing."""
        w = word.lower()
        near = [v for v in vocab
                if v.lower() != w and self._edit_le(w, v.lower(), 1)]
        # Edit-2 on a short word names half the dictionary ("sam" is two
        # from "team", "kale" two from "salt"): a keyboard slip is one
        # Damerau edit, so tier 2 only speaks for longer words.
        if not near and len(w) >= 6:
            near = [v for v in vocab
                    if v.lower() != w and self._edit_le(w, v.lower(), 2)]
        return near[0] if len(near) == 1 else None

    def ex_keyword(self, text, tool):
        t = self.tools[tool]
        nouns = t.get("nouns", {})
        low = text.lower()
        spec = [w for w in nouns.get("specific", []) if _noun_rx(w).search(low)]
        gen = [w for w in nouns.get("generic", []) if _noun_rx(w).search(low)]
        return {"specific": spec, "generic": gen}

    def _anchor_matches(self, anchor, text):
        """Spans of an anchor, with plural/morphological variants and a
        one-slip match for long single words (acceleeration -> acceleration)."""
        if not anchor:
            return []
        low = anchor.lower()
        spans = set()
        arx = re.escape(anchor).replace("_", "[_ ]+")
        for m in re.finditer(r"\b%s(?:s)?\b" % arx, text, re.I):
            spans.add((m.start(), m.end()))
        if " " not in anchor and "_" not in anchor:
            if len(low) >= 5:
                stem = low[:max(5, int(len(low) * 0.75))]
                for m in re.finditer(r"[A-Za-z0-9]+", text):
                    w = m.group(0).lower()
                    if w == low:
                        continue
                    if len(w) >= len(stem) and w.startswith(stem):
                        spans.add((m.start(), m.end()))
                    elif len(low) >= 8 and abs(len(w) - len(low)) <= 1 \
                            and self._edit_le(w, low, 1):
                        spans.add((m.start(), m.end()))
        elif "_" in anchor or " " in anchor:
            parts = [p for p in re.split(r"[_ ]+", low) if p]
            if len(parts) > 1 and all(len(p) >= 4 for p in parts):
                pat = r"\b" + r"[_ ]+".join(
                    re.escape(p) + r"\w*" for p in parts) + r"\b"
                for m in re.finditer(pat, text, re.I):
                    spans.add((m.start(), m.end()))
        return sorted(spans)

    @staticmethod
    def _meta_candidates(meta):
        """Quoted/declared string values for a missing field: schema enums
        plus values quoted in the parameter description."""
        out = []
        if not isinstance(meta, dict):
            return out
        for v in meta.get("enum") or []:
            s = str(v).strip().lower()
            if s and s not in out:
                out.append(s)
        desc = str(meta.get("description") or "").lower()
        for s in re.findall(r"['\"]([a-z0-9 _-]+)['\"]", desc):
            s = s.strip()
            if s and s not in out:
                out.append(s)
        # an unquoted example is still a declared value: "e.g. PC, Xbox",
        # "like Sushi", "such as sculpture"
        for m in re.finditer(
                r"(?:e\.g\.,?|such as|for example|like)\s+"
                r"([a-z][a-z0-9 /_+-]{1,30})", desc):
            s = re.split(r"[,.;)]|\bor\b", m.group(1))[0].strip()
            if s and s not in out:
                out.append(s)
        return out

    @staticmethod
    def _bool_presence(base, text):
        """True when a positive mention of a boolean field's concept occurs.

        Unanchored booleans are often adjectives/nouns ("detailed",
        "avoid tolls", "including human impact"), not "name true" pairs.
        A negated mention ("without detailed") is left alone."""
        low = text.lower().replace("-", " ")
        tokens = [t for t in re.split(r"[_ ]+", base.lower()) if len(t) >= 4]
        if not tokens:
            return False
        hit = False
        for token in tokens:
            stem = token[:5] if len(token) >= 5 else token
            for m in re.finditer(r"\b%s\w*" % re.escape(stem), low):
                before = low[max(0, m.start() - 28):m.start()]
                if re.search(
                        r"\b(?:without|excluding|exclude|no|not|never)\b"
                        r"|\b\w+n't\b", before):
                    continue
                hit = True
                break
            if hit:
                break
        return hit

    @staticmethod
    def _role_value(anchor, text):
        """Role fallback for string fields: origin/destination, locations,
        named agents and venues, substances, and explicit date/time words."""
        return role_value(anchor, text)

    def _anchored(self, base, anchor, text, meta=None):
        """(value, start, end) of an anchored field extraction: the value
        named by the anchor word ('base 10', 'a=2', 'location Paris').
        The span covers anchor+value so extract() can strip it."""
        # try every anchor occurrence: single-letter anchors ('a=2')
        # collide with the article 'a' and must fall through to the
        # occurrence that actually names a value. One separator word
        # ('base of 10', 'a=2', 'location: Paris') is allowed, and an
        # underscored arg name matches its spaced spelling
        # ('initial_velocity' <-> 'initial velocity')
        for a0, a1 in self._anchor_matches(anchor, text):
            if base == "value" and text[a0:a1][:1].isupper():
                # "Tahquamenon Falls State Park": a capitalized anchor
                # followed by another capitalized word is part of a name,
                # not a field label ("state: Park" read Park as the state).
                nxt = re.match(r"\s+([A-Za-z])", text[a1:])
                if nxt and nxt.group(1).isupper():
                    continue
            rest = text[a1:]
            sep = (r"\s*(?:(?:(?:of|is|to|at|equals?|by|with|for)\s+"
                   r"|(?:=|:)\s*)"
                   r"(?:(?:a|an|the)\s+)?"
                   r"(?:(?:rate|value|speed|distance|duration|height|mass|"
                   r"force|temperature|time|amount|factor|number|level|"
                   r"pressure|volume)\s+)?(?:of\s+)?)?"
                   if base == "number"
                   else r"\s*(?:(?:(?:of|is|to|equals?)\s+)|(?:=|:)\s*)?")
            msep = re.match(sep, rest, re.I)
            off = a1 + (msep.end() if msep else 0)
            while off < len(text) and text[off].isspace():
                off += 1
            lstripped = text[off:]
            if not lstripped:
                continue
            if base == "number":
                _cur = re.match(r"[$€£¥]\s*", lstripped)
                if _cur:
                    off += _cur.end()
                    lstripped = text[off:]
                # a sign attached to the figure is part of the value:
                # "b=-3" is negative three, not three. A spaced minus is
                # arithmetic, so only a tight sign counts.
                sg = re.match(r"([-+])(?=\s*\d)", lstripped)
                body = lstripped[sg.end():] if sg else lstripped
                vm = _NUMBER_RX.match(body)
                if vm:
                    v = _number_of(vm)
                    if v is None:
                        continue
                    if sg and sg.group(1) == "-":
                        v = -v
                    end = off + (sg.end() if sg else 0) + len(vm.group(0))
                    # a percent sign is part of the value, and the schema
                    # decides whether it is stored as 25 or 0.25
                    v, pct = percent_adjust(v, text[end:], meta)
                    end += pct
                    # "2 pi" is two times pi, not the integer two
                    _pim = re.match(r"\s*\u03c0|\s*\bpi\b", text[end:])
                    if _pim and isinstance(v, (int, float)):
                        v = v * math.pi
                        end += _pim.end()
                    # a unit suffix is part of the value: "100µF" is a
                    # capacitance in farads, "5ft 10in" is a height. Only
                    # when the field's description names the unit, so a
                    # sentence's own unit is never silently rescaled.
                    tgt = _target_unit(meta)
                    um = re.match(r"\s*([A-Za-z\u00b5\u03bc]{1,5})\b",
                                  text[end:])
                    uf = _unit_factor(um.group(1)) if (um and tgt) else None
                    if uf and uf[0] == tgt[0]:
                        canon = float(v) * uf[1]
                        used = end + um.end()
                        while True:
                            mm = _measure_at(text[used:])
                            if not mm or mm[1] != uf[0]:
                                break
                            canon += mm[0] * mm[2]
                            used += mm[3]
                        conv = canon / tgt[1]
                        if abs(conv - round(conv)) < 1e-9:
                            conv = int(round(conv))
                        else:
                            conv = round(conv, 12)
                        return (conv, a0, used)
                    return (v, a0, end)
                wn = word_number(lstripped)
                if wn is not None:
                    v, used = wn
                    v, pct = percent_adjust(v, lstripped[used:], meta)
                    return (v, a0, off + used + pct)
                continue
            if base == "boolean":
                vm = re.match(r"(true|false|yes|no|on|off)\b",
                              lstripped, re.I)
                if not vm:
                    continue
                v = vm.group(0).lower() in ("true", "yes", "on")
                return (v, a0, off + len(vm.group(0)))
            first = re.match(r"[A-Za-z]+", lstripped)
            if first and first.group(0).lower() in _VALUE_STOP_START:
                continue
            if lstripped[0] in "'\"`":
                q = lstripped[0]
                end = lstripped.find(q, 1)
                if end > 1:
                    v = lstripped[1:end].strip()
                    if v:
                        return (v, a0, off + end + 1)
                continue
            if not re.match(r"[A-Za-z0-9]", lstripped):
                continue
            vm = re.match(
                r"[^\n,;!?]+?(?=\s+(?:%s)\b|[,;!?]|\.(?:\s|$)|$)"
                % _VALUE_STOP, lstripped, re.I)
            if not vm:
                continue
            v = vm.group(0).strip()
            if not v or not re.search(r"[A-Za-z0-9]", v):
                continue
            # the field's own label is not its value: "genotype frequency"
            # names the argument, and the value follows ("of AA")
            labels = set(re.findall(r"[a-z]+", anchor.replace("_", " ")))
            if isinstance(meta, dict):
                labels |= set(re.findall(
                    r"[a-z]+", str(meta.get("description") or "").lower()))
            if v.lower() in labels and re.match(
                    r"\s+(?:of|in|at|for|to|is|are|by|with)\b",
                    lstripped[len(vm.group(0)):]):
                continue
            if v[:1].isupper():
                # a capitalized name keeps its connectors: "A Twist in the
                # Tale" is one value, not "A Twist"
                run = cap_run(lstripped).rstrip(".,;:!?")
                if len(run) > len(v):
                    return (run, a0, off + len(run))
            return (v, a0, off + len(vm.group(0)))
        if base == "value":
            # suffix-style noun fields ("Santa Clara County", "Louvre
            # Museum"): the value precedes the anchor. Take the short
            # phrase before it, stopping at a preposition/stop word.
            for a0, a1 in self._anchor_matches(anchor, text):
                prefix = text[:a0].rstrip()
                # Unicode word tokens: "Español" is one word, and an
                # ASCII-only class split it into "Espa"+"ol" so the value
                # was mangled and its start index missed.
                words = [(m.group(0), m.start()) for m in re.finditer(
                    r"[^\W_][\w.'&/-]*", prefix)]
                picked = []
                for w, wpos in reversed(words[-4:]):
                    if w.lower() in _VALUE_STOP_START \
                            or w.lower() in ("a", "an", "the", "my", "your",
                                             "our", "their", "its", "this",
                                             "that", "these", "those"):
                        break
                    # a name before a suffix head is capitalized ("Santa
                    # Clara County"); lowercase prose there is the request,
                    # not the value ("restaurants nearby my location")
                    if not w[:1].isupper():
                        break
                    picked.insert(0, (w, wpos))
                    if len(picked) >= 3:
                        break
                # a leading possessive/determiner modifies the name, it is
                # not part of it: "my Flow Español playlist" is a playlist
                # called Flow Español, owned by my.
                while picked and picked[0][0].lower() in (
                        "my", "our", "your", "his", "her", "their", "its",
                        "this", "that", "these", "those", "some", "any",
                        "the", "a", "an"):
                    picked.pop(0)
                if picked:
                    v = " ".join(w for w, _p in picked)
                    if re.search(r"[A-Za-z]", v) and not re.fullmatch(
                            r"[\d.,-]+", v):
                        return (v, picked[0][1], a1)
        return None

    def extract(self, text, tool):
        """Extract every declared field of the tool from the text."""
        out = {}
        t = self.tools[tool]
        stripped = text
        # contract v2 anchored fields first: "number@base" = the number
        # named by the word 'base' ("base 10", "a=2"). Anchored matches
        # are stripped from the text so the generic extractors never
        # double-consume them ("base 10 and height 5" is 2 numbers, not
        # 1 number + junk)
        # A math-expression slot takes the whole expression the sentence
        # states, not the first token of it: "y=x^2 from x=1 to x=3" is
        # x**2, and "3x^2 + 2x - 1" is one polynomial. The anchored reader
        # below stops at the first stop word, so this runs first.
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base != "value" or not (set(re.split(r"[_ ]+", anchor.lower()))
                                       & {"function", "expression", "formula",
                                          "equation", "polynomial"}):
                continue
            m = re.search(
                r"\b(?:function|polynomial|expression)\s+(?:is\s+)?"
                r"([A-Za-z0-9(][^,;]*?)"
                r"(?=\s+(?:from|between|using|at|for|with|where|over|on)\b"
                r"|[,;]|$)", text, re.I)
            if m is None:
                m = re.search(
                    r"\b(?:y|f\s*\(\s*x\s*\))\s*=\s*"
                    r"([A-Za-z0-9(][^,;]*?)"
                    r"(?=\s+(?:from|between|using|at|for|with|where|over|on)\b"
                    r"|[,;]|$)", text, re.I)
            if m is None:
                continue
            v = m.group(1).strip().rstrip(".")
            v = re.sub(r"\s+", " ", v).replace("^", "**")
            if v:
                out[field] = v
        for field, ftype in t["fields"].items():
            if "@" not in ftype or field in out:
                continue
            base, anchor = ftype.split("@", 1)
            m = self._anchored(
                base, anchor, stripped,
                meta=((t.get("field_meta") or {}).get(field)
                      if isinstance(t.get("field_meta"), dict) else None))
            if m is None:
                continue
            if base == "value" and anchor.split("_")[-1] in (
                    "function", "expression", "formula", "equation") \
                    and isinstance(m[0], str):
                m = (m[0].replace("^", "**"), m[1], m[2])
            out[field] = m[0]
            stripped = stripped[:m[1]] + " " + stripped[m[2]:]
        # a date-valued slot reads the sentence's date in the format the
        # schema declares
        stripped = date_value_fill(self, t, out, stripped)
        # A year/date/season slot takes the four-digit year the sentence
        # states before any positional fill could hand it to an unrelated
        # number argument ("in 2022" is the year, not the land area).
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype \
                    or ftype.split("@", 1)[0] != "number":
                continue
            desc = str(((t.get("field_meta") or {}).get(field) or {})
                       .get("description") or "")
            if not re.search(r"\b(?:year|date|season|month|day)s?\b",
                             field.replace("_", " ") + " " + desc, re.I):
                continue
            ym = re.search(r"\b(?:19|20)\d{2}\b", stripped)
            if ym:
                out[field] = int(ym.group(0))
                stripped = stripped[:ym.start()] + " " + stripped[ym.end():]
        # schema-declared string candidates: enum values or quoted values
        # from a parameter description ("real"/"all", "list"/"dictionary")
        lenient_meta = t.get("field_meta") or {}
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            if ftype.split("@", 1)[0] != "value":
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            for cand in self._meta_candidates(meta):
                if len(cand) < 2:
                    continue
                stem = cand[:-1] if cand.endswith("s") else cand
                if re.search(r"(?<!\w)%s(?:s|es)?(?!\w)" % re.escape(stem),
                             stripped, re.I):
                    out[field] = cand
                    break
        # a field named *unit gets the measurement unit word from the
        # query ("radius 4 inches" -> unit inches; "10 units" -> units)
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base == "value" and "currency" in anchor.lower():
                # the currency a money field is in ("20 euros", "$20"): the
                # field was declared but nothing filled it, so euros were
                # stored as a bare number
                cv = currency_value(stripped)
                if cv:
                    out[field] = cv[0]
                    rest = stripped[:cv[1]] + " " + stripped[cv[2]:]
                    # A word amount ("twenty five dollars") is only a money
                    # reading while the currency word is still attached to
                    # it; stripping first left "twenty five" and the amount
                    # field parsed nothing. Keep the text when removing the
                    # currency would destroy the only figure it has.
                    if self.ex_money(rest) is not None \
                            or RE_MONEY_BARE.search(rest):
                        stripped = rest
                continue
            if base != "value" or "unit" not in anchor.lower():
                continue
            fmeta = (lenient_meta.get(field)
                     if isinstance(lenient_meta, dict) else None)
            desc = str((fmeta or {}).get("description") or "")
            dm = re.search(r"\bdefaults?\s+(?:is|to|of)?\s*['\"]?"
                           r"([A-Za-z0-9_.\-/\u00b3\u00b2]+)",
                           desc, re.I)
            default = (dm.group(1).rstrip(".") if dm
                       else (fmeta or {}).get("default"))
            # An explicit compound unit ("km/h", "kg per m3") is the
            # answer's own unit and beats any single word.
            cm = re.search(r"\b([A-Za-z\u00b5\u03bc]{1,6})\s*(?:/|per)\s*"
                           r"([A-Za-z0-9\u00b3\u00b2\u00b5\u03bc]{1,6})\b",
                           stripped)
            if cm:
                out[field] = "%s/%s" % (cm.group(1).lower(),
                                       cm.group(2).lower())
                continue
            # one stated unit, attached to a quantity the sentence gives,
            # is the unit of the answer ("radius of 4 inches")
            stated = {m.group(1).lower() for m in _UNIT_RE.finditer(stripped)}
            if len(stated) == 1 and not (
                    default and "/" in str(default)):
                out[field] = stated.pop()
                continue
            # "in miles" states the unit the answer wants.
            im = re.search(r"\bin\s+([A-Za-z\u00b5\u03bc/\u00b3\u00b2]{1,10})\b",
                           stripped)
            if im and (_unit_factor(im.group(1).split("/")[0]) or "/" in
                       im.group(1)):
                out[field] = im.group(1).lower()
                continue
            if default not in (None, "") or re.search(
                    r"\bdefaults?\s+(?:is|to|of)\b", desc, re.I):
                # the declared default is the unit the API uses; a stray
                # measurement word in the sentence is a different slot's
                continue
            if "rating" in anchor.lower():
                um = re.search(r"\b(stars?|points?)\b", stripped, re.I) \
                    or _UNIT_RE.search(stripped)
            else:
                um = _UNIT_RE.search(stripped)
            if um:
                out[field] = um.group(1).lower()
        # booleans phrased as adjectives/nouns ("detailed", "avoid tolls",
        # "including human impact"), not as "name true"
        for field, ftype in t["fields"].items():
            if field in out or not ftype.startswith("boolean@"):
                continue
            if self._bool_presence(ftype.split("@", 1)[1], stripped):
                out[field] = True
        # "started from rest" states a zero initial speed; leave the
        # phrase out of positional number filling.
        if re.search(r"\b(?:started\s+)?from\s+rest\b|\bat\s+rest\b",
                     stripped, re.I):
            for field, ftype in t["fields"].items():
                if field in out or "@" not in ftype:
                    continue
                base, anchor = ftype.split("@", 1)
                toks = set(re.split(r"[_ ]+", anchor.lower()))
                if base == "number" and "initial" in toks \
                        and toks & {"velocity", "speed"}:
                    out[field] = 0
            stripped = re.sub(
                r"\b(?:started\s+)?from\s+rest\b|\bat\s+rest\b",
                " ", stripped, flags=re.I)
        # role-named string fields take their value from the matching
        # preposition ("from Sydney to Melbourne", "in Boston, MA")
        role_assign = []
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base != "value":
                continue
            rv = self._role_value(anchor, stripped)
            if rv is not None:
                role_assign.append((field, rv))
        for field, rv in sorted(role_assign, key=lambda x: -x[1][1]):
            out[field] = rv[0]
            stripped = stripped[:rv[1]] + " " + stripped[rv[2]:]
        # A value whose shape names its own slot: a path is a path, a
        # chemical formula is a formula, a *DB name is a database.
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, _anchor = ftype.split("@", 1)
            if base != "value":
                continue
            fmeta = ((t.get("field_meta") or {}).get(field) or {})
            key = (field + " " + str(fmeta.get("description") or "")).lower()
            if re.search(r"\b(?:path|file|filename|directory|url|uri)\b", key):
                m = re.search(
                    r"(?:[A-Za-z]:[\\/][^\s,;'\"]+"
                    r"|(?:\.{0,2}/)?(?:[\w.-]+/)+[\w.-]+"
                    r"|[\w.-]+\.(?:csv|json|txt|tsv|xlsx?|xml|pdf))",
                    stripped)
                if m:
                    out[field] = m.group(0).strip(".,;")
                    continue
            if re.search(r"\b(?:formula|compound|chemical|molecule)\b", key):
                m = re.search(r"\b(?:[A-Z][a-z]?\d*){2,}\b", stripped)
                if m and re.search(r"\d", m.group(0)):
                    out[field] = m.group(0)
                    continue
            if re.search(r"\b(?:database|db)\b", key):
                m = re.search(r"\b([A-Za-z_][\w-]*DB)\b", stripped)
                if m:
                    out[field] = m.group(0)
        # Compounding frequency is a period name: "compounded quarterly"
        # is four times a year, "monthly" twelve.
        _freq = (("semi-annually", 2), ("quarterly", 4), ("monthly", 12),
                 ("weekly", 52), ("daily", 365), ("annually", 1),
                 ("yearly", 1))
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype \
                    or ftype.split("@", 1)[0] != "number":
                continue
            hint = (field + " " + str(
                ((t.get("field_meta") or {}).get(field) or {})
                .get("description") or "")).lower()
            if not re.search(r"compound|periods?\s+per", hint):
                continue
            for w, n in _freq:
                if re.search(r"\b%s\b" % w.replace("-", r"[- ]?"),
                             stripped, re.I):
                    out[field] = n
                    break
        # named entities the sentence states but no anchor repeated
        named_fill(t, out, stripped, _ALIAS_STOP)
        # numeric fields the name anchor missed can be bound by a unique
        # descriptive word from their schema: "5 seconds" -> time,
        # "dropped from 100" -> height, "for 6 hours" -> duration.
        missing_num = [f for f, fty in t["fields"].items()
                       if "@" in fty and fty.split("@", 1)[0] == "number"
                       and f not in out]
        desc_sets = {}
        for f in missing_num:
            meta = (lenient_meta.get(f)
                    if isinstance(lenient_meta, dict) else None)
            desc = str((meta or {}).get("description") or "").lower()
            desc_sets[f] = {
                w for w in re.findall(r"[a-z]+", desc)
                if len(w) >= 4 and w not in _ALIAS_STOP}
        # A number carrying a unit the description names is that field's:
        # "for 5 seconds" is the duration, "2 m/s^2" the acceleration. Only
        # when one missing field owns the dimension, so two time fields are
        # never guessed between.
        _unit_owner = {}
        for f in missing_num:
            meta = (lenient_meta.get(f)
                    if isinstance(lenient_meta, dict) else None)
            tgt = _target_unit(meta)
            if tgt:
                _unit_owner.setdefault(tgt[0], []).append((f, tgt))
        for _dim, _owners in _unit_owner.items():
            if len(_owners) != 1:
                continue
            _f, _tgt = _owners[0]
            if _f in out:
                continue
            for _m in re.finditer(
                    r"(%s)\s*([A-Za-z\u00b5\u03bc]{1,5})\b"
                    % RE_FIGURE_SCI, stripped, re.I):
                _uf = _unit_factor(_m.group(2))
                if not _uf or _uf[0] != _tgt[0]:
                    continue
                _v = number_value(_m.group(1))
                if _v is None:
                    continue
                _conv = _v * _uf[1] / _tgt[1]
                out[_f] = (int(round(_conv))
                           if abs(_conv - round(_conv)) < 1e-9
                           else round(_conv, 12))
                stripped = stripped[:_m.start()] + " " + stripped[_m.end():]
                break
        for field in list(missing_num):
            if field in out:
                continue
            aliases = []
            for w in desc_sets.get(field, set()):
                stem = w[:5] if len(w) >= 5 else w
                owners = [g for g in missing_num
                          if g not in out and any(
                              x.startswith(stem)
                              for x in desc_sets.get(g, set()))]
                if owners == [field]:
                    aliases.append(w)
            aliases.sort(key=len, reverse=True)
            for alias in aliases:
                stem = alias[:5] if len(alias) >= 5 else alias
                rx = re.escape(stem) + r"\w*"
                m = re.search(
                    r"(?<![A-Za-z0-9^/])(%s)\s+%s\b"
                    % (RE_FIGURE_SCI, rx), stripped, re.I)
                if m is None:
                    m = re.search(
                        r"\b%s\s+(?:(?:of|is|to|at|from|equals?|=|:)\s*)?"
                        r"(%s)" % (rx, RE_FIGURE_SCI), stripped, re.I)
                if m is None:
                    continue
                v = number_value(m.group(1))
                if v is None:
                    continue
                out[field] = int(v) if v == int(v) else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
                break
        # unit-aware bind: a description that names its unit ("in seconds",
        # "meters/second") is the contract for what a number carrying that
        # unit means. Read those before positional order, which otherwise
        # hands "5 seconds" and "10 meters/second" to whichever field is
        # declared first (a measured swap: initial_velocity=5, time=10).
        for field in list(missing_num):
            if field in out:
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            desc = str((meta or {}).get("description") or "").lower()
            words = sorted({w for w in re.findall(r"[a-z\u00b5\u03bc]+", desc)
                            if _unit_factor(w)}, key=len, reverse=True)
            for w in words:
                m = re.search(r"(%s)\s*%s\b" % (RE_FIGURE_SCI, re.escape(w)),
                              stripped, re.I)
                if m is None:
                    continue
                v = number_value(m.group(1))
                if v is None:
                    continue
                out[field] = int(v) if v == int(v) else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
                break
        # positional fill (call tools only): unfilled anchored NUMBER
        # fields take the unclaimed numbers in appearance order ("gcd of
        # 12 and 18" -> num1=12, num2=18) - the declaration order is the
        # position. Model CRUD tools never declare verbs, so they stay
        # strictly named-field
        if t.get("verbs"):
            def _declared_default(f_, fty):
                # a parameter with a declared default already has the value
                # the API uses when the sentence omits it: an unclaimed
                # number in the prose must not overwrite it ("two charged
                # bodies" is a count, not the Coulomb constant).
                fmeta = (lenient_meta.get(f_)
                         if isinstance(lenient_meta, dict) else None)
                if not isinstance(fmeta, dict):
                    return False
                raw = fmeta.get("default")
                if raw in (None, ""):
                    dm = re.search(
                        r"\bdefaults?\s+(?:is|to|of)?\s*['\"]?"
                        r"([A-Za-z0-9_.\-/\u00b3\u00b2]+)",
                        str(fmeta.get("description") or ""), re.I)
                    raw = dm.group(1).rstrip(".") if dm else None
                if raw in (None, ""):
                    return False
                # only a default of this field's own type is a value the
                # API already has; "default to today" for a day count is
                # prose, and the sentence's "three days" is the argument
                if fty.startswith("number@"):
                    return number_value(str(raw)) is not None
                return True

            todo = [f_ for f_, fty in t["fields"].items()
                    if "@" in fty and fty.split("@", 1)[0] == "number"
                    and f_ not in out and not _declared_default(f_, fty)]
            # a figure already stored in another field is spoken for
            used_vals = {str(v).strip().lower() for v in out.values()
                         if not isinstance(v, (dict, list, int, float))}
            while todo:
                dm = _NUMBER_RX.search(stripped)
                if dm is None:
                    break
                v = _number_of(dm)
                if v is None or str(v).strip().lower() in used_vals:
                    stripped = stripped[:dm.start()] + " " + stripped[dm.end():]
                    continue
                f_ = todo.pop(0)
                out[f_] = v
                used_vals.add(str(v).strip().lower())
                stripped = stripped[:dm.start()] + " " + stripped[dm.end():]
            # A written-out number is much weaker evidence: it fills a field
            # only when the description names the unit right after it
            # ("5 seconds" for a duration), never a bare count in prose.
            while todo:
                wm = _WORD_NUM_START.search(stripped)
                if wm is None:
                    break
                wn = word_number(stripped[wm.start():])
                if wn is None:
                    stripped = stripped[:wm.start()] + " " + stripped[wm.end():]
                    continue
                v, used = wn
                tail = stripped[wm.start() + used:]
                um = re.match(r"\s*([A-Za-z\u00b5\u03bc]{1,12})\b", tail)
                noun = um.group(1).lower() if um else ""
                # "two numbers, say 36 and 48" counts the arguments; it is
                # not an argument. A written number directly before a
                # plural of a declared field's own name is a count of the
                # things that field measures, so it never fills one.
                if noun.endswith("s") and any(
                        f.lower().replace("_", "").startswith(
                            noun.rstrip("s"))
                        for f in t["fields"]):
                    stripped = (stripped[:wm.start()] + " "
                                + stripped[wm.start() + used:])
                    continue
                picked = None
                for f_ in todo:
                    meta = (lenient_meta.get(f_)
                            if isinstance(lenient_meta, dict) else None)
                    tgt = _target_unit(meta)
                    uf = _unit_factor(noun) if noun else None
                    if uf and tgt and uf[0] == tgt[0]:
                        picked = (f_, v * uf[1] / tgt[1])
                        break
                    words = set(re.findall(
                        r"[a-z]+", f_.replace("_", " ") + " " + str(
                            (meta or {}).get("description") or "").lower()))
                    if noun and any(w.startswith(noun[:4])
                                    for w in words if len(w) >= 4):
                        picked = (f_, v)
                        break
                if picked is None:
                    stripped = stripped[:wm.start()] + " " + stripped[wm.end():]
                    continue
                f_, val = picked
                out[f_] = int(val) if float(val).is_integer() else val
                todo.remove(f_)
                stripped = (stripped[:wm.start()] + " "
                            + stripped[wm.start() + used:])
        for field, ftype in t["fields"].items():
            if "@" in ftype or field in ("item", "title"):
                continue  # keyword fields resolved separately
            fn = getattr(self, "ex_" + ftype, None)
            if not fn:
                continue
            if ftype == "person":
                names = self.ex_person_all(stripped)
                if names:
                    out[field] = names[0]
                    if len(names) > 1:
                        out["_persons"] = names[1:]
                continue
            val = (fn(stripped, t) if ftype == "boolean"
                   else fn(stripped)) if ftype != "keyword" else None
            if val is not None:
                out[field] = val
                if ftype == "date":
                    stripped = RE_ISO.sub("", stripped)
                    # year first: "20/12/20" of "20/12/2026" left "26"
                    stripped = re.sub(
                        r"\b\d{1,2}/\d{1,2}/\d{4}\b"
                        r"|\b\d{1,2}/\d{1,2}/\d{2}\b|\b\d{4}\b",
                        "", stripped)
                elif ftype == "time":
                    stripped = RE_TIME.sub("", stripped)
                elif ftype == "money":
                    stripped = RE_MONEY.sub("", stripped)
        # a bare figure is still an amount: "i spent 25 on lunch" carries no
        # currency word, and refusing it taught the wrong lesson - the typo
        # guard wants a VISIBLE number it failed to read, not a number it was
        # never asked to read. Dates and times are stripped above already, so
        # what remains is the figure itself; the cue word disambiguates it
        # from a quantity ("bought 2 batteries for 30").
        for field, ftype in t["fields"].items():
            if ftype != "money" or out.get(field):
                continue
            # amounts trail the thing they price ("invoice Acme 400"), and
            # by now every date and time has already been claimed above.
            # _FIGURE_RX keeps a decimal together: a bare \b(\d+)\b read
            # "amount 2.5" as two hits and the last one won - an invoice for
            # 2.5 was stored as 5 (and 12.75 as 75).
            m = RE_MONEY_BARE.search(stripped)
            if m is None:
                figs = list(_FIGURE_RX.finditer(stripped))
                m = figs[-1] if figs else None
            if m is not None:
                v = figure_value(m.group(1) if m.lastindex else m.group(0))
                out[field] = int(v) if v.is_integer() else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
        # Quoted spans are arguments by convention: an id, a path, a code
        # expression or a title is quoted precisely so the reader can tell
        # it apart from the prose around it ("DNA molecule with id
        # `DNA123`"). A missing string field takes them in declaration
        # order - the same order the API's own signature lists them.
        missing_str = [f for f, fty in t["fields"].items()
                       if f not in out and "@" in fty
                       and fty.split("@", 1)[0] == "value"]
        if missing_str:
            quoted = []
            for m in re.finditer(
                    r"`([^`]+)`|\"([^\"]+)\"|(?<![A-Za-z])'([^']{2,60})'",
                    stripped):
                v = (m.group(1) or m.group(2) or m.group(3) or "").strip()
                taken = {str(x).strip().lower() for x in out.values()
                         if isinstance(x, str)}
                if v and v not in quoted and v.lower() not in taken:
                    quoted.append(v)
            for field, v in zip(missing_str, quoted):
                out[field] = v
        # A parameter's declared default is what the API uses when the
        # sentence omits it, so a call that leaves it out is still the call
        # the author specified. Read from the schema first, then from the
        # description's own "default is X" (the BFCL-style spec carries
        # defaults only in prose). Never overrides an extracted value.
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            if not isinstance(meta, dict):
                continue
            # The prose description is what the caller reads, so a default
            # it states outranks the schema's machine field when the two
            # disagree (the BFCL-style spec often carries only the prose).
            dtext = str(meta.get("description") or "")
            dm = re.search(r"\bdefaults?\s+(?:is|to|of)?\s*['\"]([^'\"]+)['\"]",
                           dtext, re.I) or re.search(
                r"\bdefaults?\s+(?:is|to|of)?\s*"
                r"([A-Za-z0-9_.\-/\u00b3]+)", dtext, re.I)
            raw = dm.group(1).rstrip(".") if dm else meta.get("default")
            if raw is None or raw == "":
                continue
            base = ftype.split("@", 1)[0]
            if base == "number":
                v = number_value(str(raw))
            elif base == "boolean":
                v = str(raw).strip().lower() in ("true", "yes", "on", "1")
            else:
                v = str(raw).strip()
            if v is None:
                continue
            out[field] = int(v) if isinstance(v, float) and v.is_integer() else v
        # A value that repeats the field's own head noun is the sentence's
        # label, not part of the name: hotel_name of "The Plaza hotel" is
        # The Plaza. Only a trailing whole word, never the whole value.
        for k, v in list(out.items()):
            if k.startswith("_") or not isinstance(v, str):
                continue
            toks = [w for w in re.split(r"[_ ]+", k.lower()) if len(w) >= 3]
            words = v.split()
            if len(toks) > 1 and len(words) > 1 \
                    and words[-1].lower().rstrip("s") in {
                    w.rstrip("s") for w in toks}:
                out[k] = " ".join(words[:-1]).strip(" ,")
        # typed span binding: a field the anchor/role grammar left empty takes
        # the sentence span that matches what its own name asks for (party
        # size, rating, place, title, service, ...). Runs before the broad
        # named-entity copy so a typed reader owns its field first.
        out["_nouns"] = self.ex_keyword(text, tool)
        # the full binding pass: title spans fill what the named-entity copy
        # left empty.
        bind_missing(self, t, out, text)
        # schema-guided containers: a tool that carries its original JSON
        # Schema can declare arrays, objects, tuples and nested combinations
        # the scalar field grammar cannot hold. The shared Rust binder fills
        # exactly those properties. Its typed value wins over a scalar guess
        # for the same property: the schema says the argument is a container,
        # so a string bound there is a type error, not a better answer.
        params = t.get("parameters")
        if isinstance(params, dict) and params:
            from core_py import schema_bind as _sb
            want = set(_sb.container_props({"parameters": params}))
            if want:
                ir = _sb.bind_ir({"name": t.get("name") or tool,
                                  "parameters": params}, text)
                if ir:
                    invalid = set(ir.get("invalid") or [])
                    for key, meta in (ir.get("arguments") or {}).items():
                        if key in want and key not in invalid \
                                and isinstance(meta, dict) \
                                and "value" in meta:
                            out[key] = meta["value"]
        # learned nouns: an item this user CONFIRMED into an archive is a
        # nameable record of that tool from then on ("add bananas" ->
        # confirm -> "mark bananas as bought" resolves; the next add is
        # immediate). Toolless entries are the legacy multi-word labels.
        if isinstance(out["_nouns"], dict) and out["_nouns"].get("specific") \
                is not None:
            for e in self._learn_get():
                if e.get("to") or not e.get("created"):
                    continue
                if e.get("tool") not in (None, tool):
                    continue
                w = (e.get("from") or "").lower().strip()
                if not w or w in out["_nouns"]["specific"]:
                    continue
                if re.search(r"\b%s\b" % re.escape(w), text.lower()):
                    out["_nouns"]["specific"].append(w)
        self._multi_slot_fill(t, text, out)
        self._canonicalize_fields(tool, t, out)
        return out

    def _multi_slot_fill(self, t, text, out):
        """Collect every value a multi-valued field can hold.

        A call may name the same slot twice ("from Boston to New York",
        "rated 4 and 5 stars").  The record keeps all of them in one
        field, joined in the order stated, because dropping one silently
        loses an argument the caller supplied.  Only specs that declare
        ``multi_fields`` participate, and each extra value is read with the
        same typed reader as the first (anchor, unit, date/time, person) -
        never "every number in the sentence".
        """
        multi = t.get("multi_fields") or ()
        if not multi:
            return
        for field in multi:
            ftype = (t.get("fields") or {}).get(field)
            if not ftype:
                continue
            base = ftype.split("@", 1)[0]
            anchor = ftype.split("@", 1)[1] if "@" in ftype else field
            vals = []
            if out.get(field) not in (None, ""):
                vals.append(out[field])
            if base in ("date", "time"):
                fn = getattr(self, "ex_dates_all" if base == "date"
                             else "ex_times_all", None)
                if fn:
                    vals.extend(fn(text))
            elif base == "person":
                vals.extend(self.ex_person_all(text))
            else:
                rest = text
                meta = ((t.get("field_meta") or {}).get(field)
                        if isinstance(t.get("field_meta"), dict) else None)
                for _ in range(4):
                    got = self._anchored(base, anchor, rest, meta=meta)
                    if got is None:
                        break
                    vals.append(got[0])
                    rest = rest[:got[1]] + " " + rest[got[2]:]
            seen, keep = set(), []
            for v in vals:
                if v in (None, ""):
                    continue
                k = str(v).strip().lower()
                if k in seen:
                    continue
                seen.add(k)
                keep.append(v)
            # A numeric slot stays a number: callers compare numbers
            # numerically, and a joined "4, 5" is no longer one. Identity
            # slots are the ones that benefit from keeping every value.
            if len(keep) > 1 and base != "number":
                out[field] = ", ".join(str(v) for v in keep[:6])

    def _canonicalize_fields(self, tool, t, out):
        """One canonical surface per extracted value.

        Two values that differ only in case, spacing, quotes or a trailing
        article are the same entity; the first spelling this tool's archive
        already knows wins, so a record added later says "New York" the way
        the first one did.  Purely lexical - no gazetteer, no dataset list.
        """
        from core_py.relevance import canonical_key, canonical_value
        alias = {}
        try:
            for rec in self._load(tool):
                for k, v in (rec or {}).items():
                    if k.startswith("_") or not isinstance(v, str) or not v:
                        continue
                    alias.setdefault(canonical_key(v), v)
        except Exception:
            alias = {}
        for k, v in list(out.items()):
            if k.startswith("_") or not isinstance(v, str):
                continue
            # The archive spelling is the only rewrite: an extracted value
            # is never edited beyond what the speaker said, because
            # "the united states" and "united states" are different strings
            # to a caller even when they name the same place.
            known = alias.get(canonical_key(canonical_value(
                v, (t.get("fields") or {}).get(k))))
            if known:
                out[k] = known

    def day_part(self, text):
        low = text.lower()
        for w in DAY_PARTS:
            if re.search(r"\b%s\b" % w, low):
                return w
        return None

    def _rank(self, tool, records, turn):
        """How well each record answers this turn, with no embedding model.

        Two arms, combined. How rare a matched word is in this store, because a
        rare word is evidence and "the" is not. Whether the match is in the
        record's own name rather than buried in its body, because a name is what
        the person used to ask. A one-slip arm keeps the typo and the plural
        that lexical identity alone would drop.

        It deliberately does not need a vector index. The review asks for hybrid
        retrieval that does not require embeddings, and the machine this runs on
        is the reason: a second model to score passages would cost more than the
        answer is worth, and it would have to be shipped, quantised and trusted.
        Lexical identity, weighted by rarity and position, is what a person's own
        records can support.
        """
        self._rank_calls = getattr(self, "_rank_calls", 0) + 1
        stop = set(("the", "and", "for", "with", "that", "this", "what",
                    "which", "who", "when", "where", "how", "was", "were",
                    "are", "is", "did", "does", "you", "your", "about",
                    "from", "into", "than", "then", "they", "them", "there",
                    "here", "have", "has", "had", "not", "but", "all", "any"))
        toks = [w for w in re.findall(r"[a-z0-9]+", (turn or "").lower())
                if len(w) >= 3 and w not in stop]
        if not toks or not records:
            return {}
        fields = list((self.tools.get(tool) or {}).get("fields") or {})
        rows = []
        for rec in records:
            head = " ".join(str(rec.get(k, "")) for k in
                            ("title", "item")).lower()
            body = " ".join(str(rec.get(f, "")) for f in fields).lower()
            rows.append((rec, head, body))
        total = float(len(rows) + 1)
        seen = dict((w, 0) for w in toks)
        for _, _, body in rows:
            for w in toks:
                if w in body:
                    seen[w] += 1
        out = {}
        for rec, head, body in rows:
            score = 0.0
            for w in toks:
                idf = 1.0 + math.log(total / (1.0 + seen[w]))
                if w in head:
                    score += 2.0 * idf
                elif w in body:
                    score += 1.0 * idf
                elif len(w) >= 5 and any(
                        _one_slip(t, w)
                        for t in re.findall(r"[a-z0-9]+", body)):
                    score += 0.5 * idf
            # Nothing here rewards being newer. Recency is not what the person
            # said, and a ranker that prefers the latest row would break a tie
            # the sentence never broke, which is the guess this arm exists to
            # avoid making.
            out[str(rec.get("id"))] = round(score, 4)
        return out

    def _named_by_title(self, records, generic=None):
        """The one record whose stored title this turn names, or None.

        A procedure called "kettle" is named by "descaling the kettle" even
        though no registered noun covers the topic. Naming one record is not
        the same as naming all of them, and asking which one makes the person
        repeat a distinction they already made.

        The generic word for a tool's rows is not a name. A row whose whole name
        is "expense" is one expense among the others, so "which expense was the
        most expensive" names the kind of row and not that row, and reading the
        generic word as a name answered with whichever row happened to be filed
        under it.
        """
        turn = set(_ALNUM_RX.findall(getattr(self, "_turn_text", "") or ""))
        if not turn:
            return None
        generic = {str(g).strip().lower() for g in (generic or [])}
        named = []
        for rec in records:
            own = _title_tokens(
                str(rec.get("title") or rec.get("item") or "").lower())
            if own and own <= turn and not own <= generic:
                named.append(rec)
        return named[0] if len(named) == 1 else None

    def _candidate_label(self, rec):
        """What a candidate is called, and how it differs from its siblings.

        A date or a clock is the usual discriminator, but a procedure has
        neither, and "kettle ()" asks the person to choose between two options
        printed identically. Fall back to the text, then to the bare name.
        """
        name = rec.get("item") or rec.get("title") or rec.get("id")
        detail = rec.get("date") or rec.get("time") or ""
        if not detail:
            body = str(rec.get("value") or "").strip()
            if len(body) > 40:
                body = body[:37] + "..."
            detail = body
        return "%s (%s)" % (name, detail) if detail else str(name)

    def resolve(self, tool, ident, query_mode=False):
        # policy filter first: records hidden from this principal never
        # resolve - not for queries, not for edits, not for deletes
        records = self._read(tool)
        t = self.tools[tool]
        # an exact stored title is an identifier, and the registry needs no
        # noun for it: "forget my test topic" names one record when a record
        # is literally called that, so it must not tie with an unrelated row
        # that merely shares a registered noun
        turn_title = (getattr(self, "_turn_titles", None) or {}).get(tool, "")
        if turn_title:
            exact = [r for r in records
                     if str(r.get("title", "")).strip().lower()
                     == turn_title.lower()]
            if len(exact) == 1:
                return ("act", exact, [])
        hard = t.get("hard_fields", [])
        nouns = ident.get("_nouns", {})
        # the subject the possessive phrase names, for the facts store (see the
        # noun matching below)
        subject = (possessive_tail(topic_text(
                       getattr(self, "_turn_text", "") or ""))
                   if t.get("unique_topic") else None)
        dp = ident.get("_day_part")
        extra_persons = ident.get("_persons") or []
        # `source` is provenance the write path fills in for every record, not
        # something the question said. Counting it as an identifier made every
        # query look identified (has_ident true, all rows matching the one
        # condition) so "do you remember my bike lock" listed the whole store
        # instead of narrowing to the bike lock. It carries no user words, so
        # it never narrows a query; the record's own fields do.
        _ident_fields = [f for f in t["fields"]
                         if f not in ("item", "title", "source")]
        has_ident = any(ident.get(f) for f in _ident_fields) \
            or nouns["specific"] or dp or extra_persons
        time_f = next((f for f, ty in t["fields"].items()
                       if ty == "time"), None)
        # The person column is a property of the tool, not of the record, and
        # it was looked up again for every row of the store on every turn.
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        person_relevant = time_f is not None or person_f is not None
        # conditions are the extracted values a query asks to AND together
        conds = [(f, str(ident[f]).lower()) for f in _ident_fields
                 if ident.get(f)]
        def _typed_eq(f, want, got):
            # money/number/date/time match by value, not substring: "5"
            # must not match 15/25/105, and a date must be that date.
            ty = t["fields"].get(f, "")
            if ty in ("money", "number"):
                try:
                    return abs(float(want) - float(
                        str(got).replace("$", "").replace(",", ""))) < 1e-9
                except (TypeError, ValueError):
                    return False
            if ty in ("date", "time"):
                return str(want).strip().lower() == str(got or "").strip().lower()
            return str(want).lower() in str(got or "").lower()

        cands = []
        near = {}   # condition key -> records matching that condition alone
        for r in records:
            ok = True
            for f in hard:
                if f in ident and ident[f] and not _typed_eq(f, ident[f], r.get(f, "")):
                    ok = False
                    break
            if not ok:
                continue
            s = 0
            all_ok = True
            for f, v in conds:
                if _typed_eq(f, v, r.get(f, "")):
                    s += 2
                    near.setdefault((f, v), []).append(r)
                elif query_mode:
                    all_ok = False
            for p in extra_persons:
                if not person_relevant:
                    continue
                if person_f and p.lower() in str(r.get(person_f, "")).lower():
                    s += 2
                    near.setdefault(("_persons", p.lower()), []).append(r)
                elif query_mode:
                    all_ok = False
            if dp:
                tt = r.get(time_f) if time_f else None
                if tt and not (DAY_PARTS[dp][0] <= tt <= DAY_PARTS[dp][1]):
                    continue
                s += 1
            nm = 0
            name_text = str(r.get("item", r.get("title", ""))).lower()
            # The facts store holds values the owner taught, and its declared
            # topic words stand in for them. The topic is what follows "my", so
            # a phrase naming another subject is about that subject: "what is my
            # office kitchen" and "when is my office lunch" are questions about a
            # kitchen and a lunch, and the office fact answered both by sharing
            # the noun. _facts_first already reads a topic this way for what-is
            # questions; the query path needs the same reading, or a declared
            # noun nominates a record the question never named.
            noun_ok = not (subject and subject not in name_text)
            for w in nouns["specific"]:
                if not noun_ok:
                    break
                if w in name_text:
                    nm += 1
                    s += 2
            # a named subject is mandatory: field matches alone cannot
            # nominate a different record for mutation ("remove the scanner
            # in the Lab" must not resolve to the monitors in the Lab)
            if nouns["specific"] and nm == 0:
                continue
            # queries are filters: every stated condition must hold
            if query_mode and not all_ok:
                continue
            if s > 0:
                cands.append((r, s))
        if not has_ident:
            one = self._named_by_title(records,
                                       (t.get("nouns") or {}).get("generic"))
            if one is not None:
                return ("act", [one], [])
            return ("all", records, [])
        if not cands:
            return ("none", [], [rs[:3] for rs in near.values()])
        rank = self._rank(tool, [r for r, _ in cands],
                          getattr(self, "_turn_text", ""))
        if query_mode:
            # A list is read top down, so the best match goes first: the
            # registry score says which records qualify, the rank says which of
            # them answers this turn.
            cands.sort(key=lambda x: (-x[1],
                                      -rank.get(str(x[0].get("id")), 0),
                                      str(x[0].get("id"))))
            return ("act", [r for r, s in cands], [])
        cands.sort(key=lambda x: (-x[1], -rank.get(str(x[0].get("id")), 0),
                                  str(x[0].get("id"))))
        top = cands[0][1]
        tied = [r for r, s in cands if s == top]
        # A tie is only real when the turn could not tell the records apart.
        # "update the procedure for descaling the kettle" names one procedure
        # even though the registry has no noun for kettle: the sentence says
        # kettle and says nothing about knives. Asking which one makes the
        # person repeat a distinction the sentence already made.
        if len(tied) > 1:
            one = self._named_by_title(tied,
                                      (t.get("nouns") or {}).get("generic"))
            if one is not None:
                tied = [one]
        if len(tied) > 1:
            # The session subject: a pronoun edit/delete ("move it to
            # Monday") was rewritten to the label of the record the last
            # turn touched, but a label is not unique - several meetings are
            # called "meeting with Nina" and several expenses "lunch". The
            # rewritten sentence is about that one record, so it wins the
            # tie its own label created; a turn that did not carry a pronoun
            # sets no subject and is never steered.
            subject = getattr(self, "_anaphor_record", None) or {}
            sid = str(subject.get("id") or "")
            if sid:
                picked = [r for r in tied if str(r.get("id")) == sid]
                if picked:
                    tied = picked
        if len(tied) > 1:
            # Two records can both be named and still not be equally good
            # answers. This is the hybrid arm and it only speaks inside a tie,
            # so a choice the registry already made is never overruled, but a
            # tie the store itself can separate stops being a question for the
            # person.
            best = max(rank.get(str(r.get("id")), 0) for r in tied)
            winners = [r for r in tied
                       if rank.get(str(r.get("id")), 0) == best]
            if best > 0 and len(winners) == 1:
                tied = winners
        if len(tied) == 1:
            return ("act", tied, [])
        if len(cands) > 1 and top - cands[1][1] >= 2:
            return ("act", [cands[0][0]], [])
        return ("ambiguous", tied, [])
