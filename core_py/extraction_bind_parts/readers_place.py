"""Span readers for names, places, parties, ratings and time."""
import re

from core_py.shared import WEEKDAY_NAMES
from core_py.shared_words import DATE_WORDS
from core_py.extraction_values import _cap_spans, _unit_factor
_unit_family = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'unit_family')
from core_py.extraction_bind_parts.common import (_clean, _number_at,
                                                  _np_before, _strip_det)
from core_py.extraction_bind_parts.lexicons import (MEDIA_HEADS, SHAPE_HEADS,
                                                    VENUE_HEADS, _DETERMINERS,
                                                    _HOUR_WORD_RE, _MONTH_RE, _MONTHS,
                                                    _NP_BREAK, _NP_CONNECT, _POSSESSIVE,
                                                    _TITLE_LEAD,
                                                    _UNIT_WORD_ALT,
                                                    _US_STATE_ABBR, _WD_RE)
from core_py.extraction_bind_parts.names import (_NAME_CONNECT,
                                                 _NAME_LEAD,
                                                 _strip_span_punct,
                                                 _trim_name)


def _type_spans(text):
    heads = "|".join(MEDIA_HEADS + VENUE_HEADS + SHAPE_HEADS)
    out = []
    for m in re.finditer(r"\b(%s)(?:s|es)?\b" % heads, text, re.I):
        head = m.group(0)
        out.append(("type", head, m.start(), m.end(), 1.0))
        # modifiers directly before the head make the longer type phrase:
        # "movie schedule", "TV show", "animated movies"
        mods = []
        for wm in reversed(list(re.finditer(r"[^\W_]+", text[:m.start()]))[
                -2:]):
            w = wm.group(0)
            if w.lower() in _TYPE_MOD_STOP or w.isdigit() \
                    or (w[0].isupper() and w.lower() != "tv"):
                break
            mods.insert(0, w)
        if mods:
            out.append(("type", " ".join(mods + [head]),
                        text.find(mods[0], 0, m.start()), m.end(),
                        2.0 + len(mods)))
    return out


_TYPE_MOD_STOP = set(_DETERMINERS) | set(_TITLE_LEAD) | {
    "at", "in", "on", "for", "to", "from", "with", "by", "under", "over",
    "about", "near", "around", "please", "rated", "starred", "reviewed",
}


def _select_spans(text):
    return [("select", m.group(1).lower(), m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b(this|that|these|those|current)\b",
                                 text, re.I)]


def _artist_spans(text):
    out = []
    for m in re.finditer(r"\b(?:by|from|of|with|artist)\s+", text, re.I):
        v, s, e = _cap_run_at(text, m.end())
        if v:
            out.append(("artist", v, s, e, 3.0))
    for m in re.finditer(r"\b(anything|something|songs?|music)\s+",
                         text, re.I):
        v, s, e = _cap_run_at(text, m.end())
        if v:
            out.append(("artist", v, s, e, 2.0))
    for m in re.finditer(r"\b(%s)\b" % "|".join(MEDIA_HEADS), text, re.I):
        phrase, pos = _np_before(text, m.start(1))
        phrase, _det = _strip_det(phrase)
        if phrase:
            start = text.find(phrase, pos, m.start(1))
            if start >= 0:
                out.append(("artist", phrase, start,
                            start + len(phrase), 1.5))
    return out


def _cap_run_at(text, pos):
    """The capitalized run starting at-or-after text[pos] (leading space ok)."""
    m = re.match(r"\s*", text[pos:])
    p = pos + m.end()
    if p >= len(text) or not text[p].isupper():
        return ("", p, p)
    run = ""
    for v, s, e in _cap_spans(text[p:], source_spelling=True):
        if s == 0:
            run = v
            return (run, p, p + len(run))
    return ("", p, p)


def _service_spans(text):
    out = []
    for m in re.finditer(r"\b(?:on|using|via|through|use)\s+", text, re.I):
        v, s, e = _cap_run_at(text, m.end())
        if v and v.lower() not in DATE_WORDS:
            out.append(("service", v, s, e, 2.0))
    return out


def _playlist_spans(text):
    out = []
    for m in re.finditer(r"\bplaylists?\b", text, re.I):
        phrase, pos = _np_before(text, m.start())
        value, det = _strip_det(phrase)
        if det in _POSSESSIVE:
            out.append(("owner", det, pos, pos + len(det), 3.0))
        if value:
            start = text.find(value, pos, m.start())
            if start >= 0:
                out.append(("playlist", value, start,
                            start + len(value), 4.0))
    if not any(k == "playlist" for k, *_ in out):
        # "add this album to Old School Death Metal": the target after "to"
        # is the list even when the word playlist is not said.
        for m in re.finditer(r"\b(?:to|onto|into)\s+", text, re.I):
            tail = text[m.end():]
            words = []
            for wm in re.finditer(r"[^\W_]+(?:['\u2019-][^\W_]+)?", tail):
                w = wm.group(0)
                if words and (w.lower() in {"under", "for", "at", "in",
                                            "on", "by", "please"}):
                    break
                if len(words) >= 6:
                    break
                words.append(w)
            value, det = _strip_det(" ".join(words))
            if det in _POSSESSIVE:
                out.append(("owner", det, m.end(), m.end() + len(det), 2.0))
            if value and any(v not in _NP_CONNECT for v in value.lower().split()):
                start = text.find(value, m.end())
                if start >= 0:
                    out.append(("playlist", value, start,
                                start + len(value), 2.0))
    for m in re.finditer(r"\bunder\s+(my|our|your|his|her|their)\s+name",
                         text, re.I):
        out.append(("owner", m.group(1).lower(), m.start(1), m.end(1), 3.0))
    return out


def _party_spans(text):
    out = []
    for m in re.finditer(
            r"\b(?:for|party of|group of|table for|spot for|sot for"
            r"|reservation for|booking for|book for)\s+(?:a\s+|an\s+)?",
            text, re.I):
        got = _number_at(text, m.end())
        if not got:
            continue
        v, end = got
        tail = text[end:end + 16].lower()
        if re.match(r"\s*(?:am|pm|o'clock|stars?|points?|out of|/\s*\d"
                    r"|days?|hours?|weeks?|months?|years?|minutes?"
                    r"|dollars?|euros?|bucks?|thousand|million)", tail):
            continue
        # any measurement unit means the number is a quantity, not a party
        _um = re.match(r"([A-Za-z]+)", tail.strip())
        if _um and _unit_factor(_um.group(1)):
            continue
        people = re.match(r"\s*(people|persons?|guests?|adults?|kids?"
                          r"|children|diners|of us)", tail)
        out.append(("party_num", v, m.end(), end,
                    3.0 if people else 1.5))
        out.append(("number", v, m.end(), end, 1.0))
    for m in re.finditer(
            r"\b(\d+|%s)\s+(?:people|persons?|guests?|adults?|children)"
            % _HOUR_WORD_RE, text, re.I):
        v = _number_at(text, m.start(1))
        if v:
            out.append(("party_num", v[0], m.start(1), m.end(), 3.0))
    for m in re.finditer(
            r"\bfor\s+((?:my|me|i|we|us|our|his|her|their|the|a)\b"
            r"[^,.!?;]{1,60})", text, re.I):
        phrase = m.group(1)
        cut = re.split(r"\b(?:at|in|on|near|nearby|from|with|by|to|under"
                       r"|restaurant|hotel|bar|tavern|bistro|cinema)\b",
                       phrase, maxsplit=1, flags=re.I)[0].strip()
        if not cut:
            continue
        if re.search(r"\b(?:and|me|i|my|we|us|our)\b", cut, re.I) \
                or re.search(r"[A-Z]", cut):
            if not re.search(r"\b\d", cut):
                out.append(("party_desc", _clean(cut), m.start(1),
                            m.start(1) + len(cut), 2.0))
    # no "for": "Book me and my nieces a reservation"
    for m in re.finditer(
            r"\b((?:me|us|i)\s+and\s+(?:my|our|the)\b[^,.!?;]{0,40})",
            text, re.I):
        cut = re.split(r"\b(?:a|an|the)\s+(?:reservation|table|spot|booking)\b",
                       m.group(1), maxsplit=1, flags=re.I)[0].strip()
        if cut:
            out.append(("party_desc", _clean(cut), m.start(1),
                        m.start(1) + len(cut), 2.0))
    return out


def _rating_spans(text):
    out = []
    wn = _HOUR_WORD_RE
    m = re.search(r"\b(\d+(?:\.\d+)?|%s)\s*(?:out of|/|of)\s*"
                  r"(\d+(?:\.\d+)?)\b" % wn, text, re.I)
    if m:
        v = _number_at(text, m.start(1))
        d = _number_at(text, m.start(2))
        if v and d:
            out.append(("rating_num", v[0], m.start(1), m.end(1), 4.0))
            out.append(("rating_den", d[0], m.start(2), m.end(2), 4.0))
    for m in re.finditer(r"\b(\d+(?:\.\d+)?|%s)\s*(stars?|points?)\b"
                         % wn, text, re.I):
        v = _number_at(text, m.start(1))
        if v:
            out.append(("rating_num", v[0], m.start(1), m.end(1), 3.0))
        out.append(("unit", m.group(2).lower(), m.start(2), m.end(2), 3.0))
    for m in re.finditer(r"\b(?:score|rating|rated)\s*(?:of|is|:)?\s*"
                         r"(\d+(?:\.\d+)?|%s)" % wn, text, re.I):
        v = _number_at(text, m.start(1))
        if v:
            out.append(("rating_num", v[0], m.start(1), m.end(1), 3.0))
    for m in re.finditer(r"\b(?:give|gave|award|a score of)\s+"
                         r"(\d+(?:\.\d+)?|%s)" % wn, text, re.I):
        v = _number_at(text, m.start(1))
        if v:
            out.append(("rating_num", v[0], m.start(1), m.end(1), 2.0))
    return out


def _temporal_spans(text):
    pats = [
        r"\b(?:now|today|tonight|tomorrow|yesterday)\b",
        r"\bthis\s+(?:morning|afternoon|evening|week|weekend|month|year"
        r"|spring|summer|autumn|fall|winter)\b",
        r"\bnext\s+(?:year|week|month|weekend|%s|%s)\b" % (_WD_RE, _MONTH_RE),
        r"\blast\s+(?:year|week|month|night)\b",
        r"\b%s\b" % _WD_RE,
        r"\b(?:%s)\s+the\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"
        % _MONTH_RE,
        r"\b(?:%s)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b" % _MONTH_RE,
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b(?:at|by|around|before|after|in)\s+(?:\d{1,2}(?::\d{2})?"
        r"\s*(?:am|pm|o'clock)|noon|midnight|%s\s*(?:am|pm))"
        % _HOUR_WORD_RE,
        r"\b(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|noon|midnight)\b",
        r"\b[A-Za-z]+\s+o'clock\b",
        r"\b%s\s*(?:am|pm)\b" % _HOUR_WORD_RE,
        r"\b(?:\d+|%s)\s+(?:hours?|days?|weeks?|months?|years?|minutes?)"
        r"\s+from\s+now\b" % _HOUR_WORD_RE,
        r"\bin\s+(?:\d+|%s)\s+(?:hours?|days?|weeks?|months?|years?"
        r"|minutes?)\b" % _HOUR_WORD_RE,
        r"\b(?:in|within)\s+the\s+next\s+(?:\d+|%s)\s+"
        r"(?:hours?|days?|weeks?|months?)\b" % _HOUR_WORD_RE,
    ]
    out = []
    for p in pats:
        for m in re.finditer(p, text, re.I):
            v = _clean(m.group(0))
            if v:
                out.append(("temporal", v, m.start(), m.end(),
                            1.0 + len(v.split())))
    return out


#: Full state names as phrases.  ``_US_STATES`` is a set of words (it was
#: built with ``split()``), so "new hampshire" is stored there as two entries
#: and matching it would read "New" as a state.  The phrase list is the unit
#: a place actually uses.
_US_STATE_PHRASES = tuple(sorted("""
alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware
|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana
|maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|montana
|nebraska|nevada|new hampshire|new jersey|new mexico|new york
|north carolina|north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island
|south carolina|south dakota|tennessee|texas|utah|vermont|virginia|washington
|west virginia|wisconsin|wyoming
""".replace("\n", "").split("|"), key=len, reverse=True))
_STATE_NAME_RE = "|".join(re.escape(s) for s in _US_STATE_PHRASES)
_STATE_ABBR_RE = "|".join(sorted(
    ("".join(re.escape(ch.upper()) + r"\.?" for ch in a)
     for a in _US_STATE_ABBR),
    key=len, reverse=True))
#: State names match in any case; two-letter abbreviations only uppercase.
#: Lowercase "in"/"me" are words, not Indiana and Maine.
_STATE_NAME_WORD_RE = re.compile(
    r"(?<![A-Za-z])(?:%s)(?![A-Za-z])" % _STATE_NAME_RE, re.I)
_STATE_ABBR_WORD_RE = re.compile(
    r"(?<![A-Za-z])(?:%s)(?![A-Za-z])" % _STATE_ABBR_RE)


def _state_matches(text):
    """(start, end, spelling) of every state name or abbreviation, in order."""
    spans = [(m.start(), m.end(), m.group(0))
             for m in _STATE_NAME_WORD_RE.finditer(text)]
    spans += [(m.start(), m.end(), m.group(0))
              for m in _STATE_ABBR_WORD_RE.finditer(text)]
    return sorted(set(spans))

#: Words that end the name run before a state: the place is what follows
#: them ("between Boston, MA"), never the sentence machinery before it.
_PLACE_STOP = set(_NP_BREAK) | set(_DETERMINERS) | set(_NAME_CONNECT) | {
    "between", "also", "both", "please", "what", "which", "where", "who",
    "how", "is", "are", "was", "were", "has", "have", "that", "this",
    "these", "those", "for", "with", "without", "distance",
} | {str(w).lower() for w in _TITLE_LEAD}


def _city_state_spans(text):
    """Contiguous city/state places: "Boston, MA", "Washington, D.C.".

    The full place is one span, and its city and state are separate typed
    spans over the same text - a city field must never be handed the bare
    state ("MA") just because the state was the last capitalized token.
    """
    out = []
    for start, end, _spelling in _state_matches(text):
        # walk back over the city: up to four capitalized words, across the
        # comma the place writes between city and state.
        j = start
        while j > 0 and text[j - 1] in " \t":
            j -= 1
        if j > 0 and text[j - 1] == ",":
            j -= 1
            while j > 0 and text[j - 1] in " \t":
                j -= 1
        words, k = [], j
        while len(words) < 4:
            wm = re.search(r"([A-Z][\w.'-]*)\s*$", text[:k])
            if not wm or wm.group(1).lower() in _PLACE_STOP:
                break
            words.insert(0, wm.group(1))
            k = wm.start()
        if not words:
            continue
        city = " ".join(words)
        state = text[start:end]
        trim = 1 if state.endswith(".") and "." not in state[:-1] else 0
        state = state[:len(state) - trim]
        full_end = end - trim
        full = text[k:full_end].strip()
        out.append(("place", full, k, full_end, 3.0))
        out.append(("place_city", city, k, k + len(city), 2.5))
        out.append(("place_state", state, start, start + len(state), 2.5))
    return out


def _is_date_word(word):
    """A month, weekday, era or relative date word, singular or plural."""
    w = str(word or "").lower().strip(".,")
    if w in ("a.d", "b.c", "ad", "bc", "ce", "bce"):
        return True
    return (w in _MONTHS or w in DATE_WORDS or w in WEEKDAY_NAMES
            or w.rstrip("s") in WEEKDAY_NAMES or w.rstrip("s") in DATE_WORDS)


def _place_spans(text):
    out = _city_state_spans(text)
    paired = [(s, e) for kind, _v, s, e, _sc in out if kind == "place"]
    for m in re.finditer(r"\b(?:in|at|near|from|to|of|around|outside|inside"
                         r"|across|toward|towards|between)\s+", text, re.I):
        prep = text[m.start():m.end()].strip().lower()
        score = 3.0 if prep in ("in", "near", "from", "outside") else 2.0
        # Every name the preposition governs, not just the first: "between
        # Boston, MA, and Washington, D.C." names two places, and a run that
        # stops at the first leaves the second to a weaker reader.
        last_end = 0
        for v, s, e in _cap_spans(text[m.end():], source_spelling=True):
            gap = text[m.end() + last_end:m.end() + s]
            if last_end and not re.fullmatch(
                    r"[\s,]*(?:and|&)?[\s,]*", gap, re.I):
                break
            v = _strip_span_punct(v)
            v = _strip_span_punct(_trim_name(v, lead=False))
            # "New York, NY in December": the place ends where a temporal
            # phrase begins, and the month is its own span.
            # "Hyderabad in Fahrenheit" is the same shape with a unit.
            v = re.split(
                r"\s+(?:in|on|at)\s+(?=(?:%s|%s|\d|%s))"
                % (_MONTH_RE, _WD_RE,
                   _UNIT_WORD_ALT),
                v, maxsplit=1, flags=re.I)[0]
            if not v or v.split()[0].lower() in _NAME_LEAD:
                continue
            words = [w.lower().strip(".,") for w in v.split()]
            if words and all(_is_date_word(w) or _unit_family(w)
                             for w in words):
                # a date or a unit is not a place: "in December",
                # "in Celsius" name a time and a scale.
                continue
            if any(ps <= m.end() + s
                   and m.end() + s + len(v) <= pe for ps, pe in paired):
                continue  # already read as a city/state pair
            out.append(("place", v, m.end() + s, m.end() + s + len(v), score))
            out.extend(_split_place(text, v, m.end() + s))
            last_end = e
    # A state named on its own is a place too, unless it is the state of a
    # city/state pair already read above ("Washington" in "Washington, D.C."
    # is the city, not the state of Washington).
    for start, end, _spelling in _state_matches(text):
        if any(s <= start and end <= e for s, e in paired):
            continue
        v = text[start:end].rstrip(".")
        out.append(("place", v, start, start + len(v), 1.0))
        out.append(("place_state", v, start, start + len(v), 1.5))
    for m in re.finditer(r"\bhere\b", text, re.I):
        out.append(("place", "here", m.start(), m.end(), 2.0))
    return out


def _split_place(text, v, s):
    """City/state pieces of one place span: "Boston, MA", "Olvey New Hampshire".

    The state is the longest suffix the place names (a two-word state such as
    New Hampshire is one state, not a city called New), and the city keeps
    everything before it - never just the last token of a longer name.
    """
    out = []
    words = [(m.group(0), m.start(), m.end())
             for m in re.finditer(r"[^\W_]+\.?", v)]
    if len(words) < 2:
        return out
    state_start = None
    for i in range(len(words)):
        suffix = " ".join(w[0].strip(".").lower() for w in words[i:])
        if suffix in _US_STATE_PHRASES:
            state_start = i
            break
    if state_start is None:
        last = words[-1][0]
        if re.sub(r"[^a-z]", "", last.lower()) in _US_STATE_ABBR:
            state_start = len(words) - 1
    if state_start is None or state_start == 0:
        return out
    city = v[:words[state_start][1]].strip(" ,")
    state = v[words[state_start][1]:].strip(" ,.")
    if city:
        start = s + v.find(city)
        out.append(("place_city", city, start, start + len(city), 2.5))
    if state:
        start = s + v.find(state, words[state_start][1])
        out.append(("place_state", state, start, start + len(state), 2.5))
    return out


def _spatial_spans(text):
    pats = [
        r"\bwithin\s+walking\s+distance\b", r"\bwalking\s+distance\b",
        r"\bnot\s+far\b", r"\bfar\s*away\b", r"\bfaraway\b",
        r"\bnearby\b", r"\bneighboring\b", r"\bneighbouring\b",
        r"\bnearest\b", r"\bclosest\b", r"\bnext to\b",
        r"\bclose to\b", r"\bclose by\b",
        r"\bin the (?:neighborhood|neighbourhood|area"
        r"|vicinity)\b",
        r"\b(?:north|south|east|west)\s+of\b",
        r"\b\d+\s*(?:miles?|kilometers?|km|minutes?)\s+away\b",
        r"\baround\b", r"\bnear\b",
    ]
    out = []
    for p in pats:
        for m in re.finditer(p, text, re.I):
            out.append(("spatial", _clean(m.group(0)), m.start(), m.end(),
                        2.0 + len(m.group(0))))
    return out


def _venue_spans(text):
    out = []
    heads = "|".join(VENUE_HEADS)
    for m in re.finditer(r"\b(%s)\b" % heads, text, re.I):
        mods = []
        start = m.start(1)
        for wm in reversed(list(re.finditer(
                r"[^\W_]+(?:['\u2019-][^\W_]+)?", text[:m.start(1)]))):
            w = wm.group(0)
            if len(mods) >= 3 or w.lower() in _VENUE_STOP or w.isdigit():
                break
            mods.insert(0, w)
            start = wm.start()
        phrase = " ".join(mods + [m.group(1)])
        out.append(("venue", phrase, start, m.end(1),
                    2.0 + len(mods)))
        if mods:
            # the modifiers of a venue phrase are its cuisine/facility words
            # ("gluten free restaurant", "seafood restaurant", "indoor bar")
            out.append(("cuisine", " ".join(mods), start,
                        start + len(" ".join(mods)), 1.5 + len(mods)))
    return out


_VENUE_STOP = set(_DETERMINERS) | {
    "at", "in", "on", "for", "to", "from", "by", "with", "under", "over",
    "about", "near", "around", "please", "book", "find", "get", "show",
    "play", "add", "rate", "give", "tell", "need", "want", "like", "looking",
    "reservation", "table", "spot", "sot", "a", "an", "the", "of", "and",
    "serves", "serving", "served", "that", "which", "is", "are", "was",
    "open", "opens", "until", "within", "walking", "distance",
}
