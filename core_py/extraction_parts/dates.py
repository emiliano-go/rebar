"""Dates half of ExtractionMixin."""
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401


class DatesMixin:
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
        # a month and a year with no day is still a stated date: "next
        # month (April 2022)" is April 2022, and the first of the month is
        # the safe edge the range code already uses for a stated period.
        my = re.search(r"\b%s\.?\s*,?\s*(\d{4})\b" % mon, low)
        if my:
            mm = STATED_MONTHS.get(my.group(1)[:3])
            if mm:
                try:
                    return _dt.date(int(my.group(2)), mm, 1).isoformat()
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
                if w in WEEKDAY_NAMES:
                    import datetime as _dt
                    delta = (WEEKDAY_NAMES.index(w) - base.weekday()) % 7
                    return (base + _dt.timedelta(days=delta)).isoformat()
                return d
        # a slipped weekday ("frday", "fridday") is still that day when
        # exactly one weekday name is one edit away
        for tok in re.findall(r"[a-z]+", low):
            if len(tok) >= 4:
                near = [w for w in WEEKDAY_NAMES if w in week
                        and self._edit_le(tok, w, 1)]
                if len(near) == 1:
                    import datetime as _dt
                    delta = (WEEKDAY_NAMES.index(near[0]) - base.weekday()) % 7
                    return (base + _dt.timedelta(days=delta)).isoformat()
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
        # a comma between a date and its year is punctuation, not a list
        # separator: "March 10th, 2023", "15th October,2023"
        text = re.sub(r",(?=\s*(?:19|20)\d{2}\b)", "", text or "")
        out = []
        for chunk in list_chunks(text):
            # "from July 10 to July 20" is two dates in one breath: "to"
            # separates the ends of a range, not only list items
            for part in re.split(r"\bto\b", chunk):
                d = self.ex_date(part)
                if d and not re.search(r"\b(?:19|20)\d{2}\b", part) \
                        and out:
                    # a range's second end inherits the first one's year
                    d = self.ex_date(
                        re.sub(r"[^\w\s]+$", "", part.rstrip())
                        + " " + out[-1][:4]) or d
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
    def day_part(self, text):
        low = text.lower()
        for w in DAY_PARTS:
            if re.search(r"\b%s\b" % w, low):
                return w
        return None
