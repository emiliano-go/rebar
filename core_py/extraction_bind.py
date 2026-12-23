"""Slot/field binding: fill missing call arguments from the sentence's spans.

The anchor grammar reads an argument only when the sentence repeats the
parameter's own word ("city Paris"), and the role fallback covers a handful
of preposition families. Prose names things without either: "book spot for
two at City Tavern" has a party size and a venue, "play the newest melody on
Last Fm" has a sort and a service, "in Olvey New Hampshire" has a city and a
state in one breath.

This module reads the sentence once into typed spans (a title, a place, a
person, a temporal phrase, a number with its role, ...) and binds each span
to the declared field whose own name, anchor or schema description asks for
that kind. Binding is additive: it only fills fields the earlier passes left
empty, so it can add an argument but never rewrite one. The lexicons are
general English and schema vocabulary (media nouns, venue heads, weekdays,
weather words, state names); nothing here is specific to one benchmark.
"""
import os
import re

from core_py.shared import (NUM_WORDS, WEEKDAY_NAMES, CREATE_VERBS,
                            DELETE_VERBS, EDIT_VERBS, QUERY_VERBS)
from core_py.shared_words import DATE_WORDS
from core_py.extraction_values import (_WORD_NUM_START, _cap_spans,
                                       _unit_factor, word_number)
from core_py.call_plan import (TYPED_BINDER_ENV,
                               _value_fits_base as _base_value_fits,
                               typed_binder_on)
from organ.call_binder import (EXTRA_READERS, UNIT_FAMILIES,
                               affinity as _field_affinity, bind_fields,
                               measure_system as _measure_system,
                               unit_family as _unit_family,
                               wants_fraction as _wants_fraction,
                               _scaled_number)


# A figure the sentence writes with its unit ("10cm", "5 Tesla", "3 meters")
# is still the number an int/float parameter declares.  The unit is the
# sentence's, not the value's: keeping it turns a numeric argument into a
# string the API cannot use, and dropping the whole span loses the number.
_NUMERIC_WITH_UNIT = re.compile(
    r"^\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*"
    r"(?:[A-Za-z%°µ]+(?:/[A-Za-z0-9²³^]+)?)?\s*$")


def numeric_value(value):
    """The number a value states, or None.

    Ints/floats pass through; a string is read only when it is a figure with
    an optional trailing unit ("10cm" -> 10, "2.5 kg" -> 2.5).  A string that
    carries anything else ("3x^2", "Boston") is not a number.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    m = _NUMERIC_WITH_UNIT.match(str(value))
    if not m:
        return None
    raw = m.group(1)
    if "," in raw and "." not in raw and "e" not in raw.lower() \
            and len(raw.rsplit(",", 1)[-1]) == 3:
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    num = float(raw)
    return int(num) if num.is_integer() else num


def _value_fits_base(value, base, meta=None):
    """``_base_value_fits`` plus the numeric-with-unit reading.

    The base-type filter is the binder's type contract; a numeric string with
    a trailing unit is a number for that contract (the unit is stripped when
    the value is bound), so it must not be refused here and then silently
    dropped by the caller.
    """
    if base == "number" and not ((meta or {}).get("enum")) \
            and numeric_value(value) is not None:
        return True
    return _base_value_fits(value, base, meta)

# ---------------------------------------------------------------------------
# general lexicons
# ---------------------------------------------------------------------------

# Media/work heads: the noun a person uses for the kind of thing they mean
# ("this track", "the TV show", "a good song"). General English categories,
# not one dataset's labels.
MEDIA_HEADS = (
    "song", "track", "tune", "album", "single", "melody", "symphony",
    "music", "artist", "band", "singer", "movie", "film", "show", "series",
    "saga", "book", "novel", "textbook", "game", "picture", "painting",
    "playlist", "station", "podcast", "episode", "video", "work", "story",
)

# A place a reservation is made at: the head noun of the venue phrase.
VENUE_HEADS = (
    "restaurant", "bar", "tavern", "bistro", "cafe", "café", "joint",
    "diner", "pub", "grill", "kitchen", "eatery", "spa", "cinema",
    "theater", "theatre", "hotel", "museum", "park", "house", "place",
    "hall", "club", "lounge",
)

# Heads that name the shape of an answer rather than a thing ("the movie
# schedule", "a list"): they make a type phrase with a modifier in front.
SHAPE_HEADS = ("schedule", "list", "menu", "catalog", "catalogue", "type",
               "details", "information", "info", "status", "times", "time",
               "showtimes", "showtime")

# Weather conditions a forecast can be asked about.
WEATHER_WORDS = (
    "rain", "rainy", "raining", "snow", "snowy", "snowing", "fog", "foggy",
    "storm", "stormy", "sunny", "sunshine", "cloudy", "clouds", "overcast",
    "clear", "windy", "wind", "humid", "humidity", "drizzle", "thunder",
    "hail", "mist", "freezing", "warm", "cold", "hot", "cool",
)

# A quality someone sorts results by ("the best bistro", "the top fifty").
SUPERLATIVES = (
    "best", "worst", "cheapest", "closest", "nearest", "newest", "oldest",
    "top", "good", "great", "popular", "highest", "lowest", "finest",
    "favorite", "favourite", "latest", "biggest", "smallest", "most",
)

# Words that lead a request rather than name its object: stripped from the
# front of a capitalized run before it is read as a title.
_TITLE_LEAD = set(CREATE_VERBS) | set(QUERY_VERBS) | set(EDIT_VERBS) \
    | set(DELETE_VERBS) | set("""
    can could would will please want need like looking look
    find get show see play watch read rate book add give tell what when
    where who which how
    """.split())

_DETERMINERS = {"the", "a", "an", "my", "your", "our", "his", "her",
                "their", "this", "that", "these", "those", "any", "some"}

_POSSESSIVE = ("my", "our", "your", "his", "her", "their", "its")

_US_STATES = frozenset("""
alabama alaska arizona arkansas california colorado connecticut delaware
florida georgia hawaii idaho illinois indiana iowa kansas kentucky louisiana
maine maryland massachusetts michigan minnesota mississippi missouri montana
nebraska nevada new-hampshire new-jersey new-mexico new-york north-carolina
north-dakota ohio oklahoma oregon pennsylvania rhode-island south-carolina
south-dakota tennessee texas utah vermont virginia washington west-virginia
wisconsin wyoming
""".replace("-", " ").split())
_US_STATE_ABBR = frozenset("""
al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo
mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy
dc pr vi mp gu as
""".split())

_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_MONTH_RE = ("jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may"
             "|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?"
             "|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_WD_RE = "|".join(WEEKDAY_NAMES)
_HOUR_WORD_RE = ("zero|one|two|three|four|five|six|seven|eight|nine|ten"
                 "|eleven|twelve")

#: Every unit word the binder knows, longest first (regex alternation).
_UNIT_WORD_ALT = "|".join(sorted(
    {w for words in UNIT_FAMILIES.values() for w in words},
    key=len, reverse=True))


def _number_at(s, start):
    """(value, end) for a written or digit number at s[start:], or None."""
    m = re.match(r"\d+(?:\.\d+)?", s[start:])
    if m:
        v = float(m.group(0))
        return (int(v) if v.is_integer() else v, start + m.end())
    m = _WORD_NUM_START.match(s[start:])
    if m:
        wn = word_number(s[start:])
        if wn is not None:
            return (wn[0], start + wn[1])
    return None


def _clean(v):
    return v.strip(" \t,;:!?.").strip()


def _np_before(text, pos, limit=6):
    """The noun phrase ending just before text[pos] (playlist, venue title)."""
    words = []
    for m in reversed(list(re.finditer(r"[^\W_]+(?:['\u2019-][^\W_]+)?|&",
                                      text[:pos]))):
        w = m.group(0)
        if w.lower() in _NP_BREAK:
            break
        if w == "&" or w.lower() in _NP_CONNECT or re.match(r"^\d+$", w):
            words.insert(0, w)
            if len(words) >= limit:
                break
            continue
        words.insert(0, w)
        if len(words) >= limit:
            break
    return " ".join(words), (text.find(words[0], 0, pos) if words else pos)


_NP_CONNECT = {"and", "the", "of", "at", "in", "a", "an", "de", "la", "le",
               "&", "my", "your", "our", "his", "her", "their", "s"}
_NP_BREAK = {"to", "onto", "into", "from", "for", "under", "over", "with",
             "by", "on", "please", "add", "play", "put", "queue", "include",
             "get", "find", "show", "give", "tell", "book", "rate", "search"}


def _strip_det(phrase):
    """(phrase without a leading determiner, the determiner or '')."""
    toks = phrase.split()
    det = ""
    if toks and re.match(r"^[A-Za-z][\w'-]*'s$", toks[0]):
        # "jerry's Classical Moments": the possessor owns the name, it is
        # not part of it.
        return " ".join(toks[1:]), toks[0]
    while toks and toks[0].lower() in _DETERMINERS | {"under"}:
        det = det or toks[0].lower()
        toks.pop(0)
    return " ".join(toks), det


# ---------------------------------------------------------------------------
# span readers: each returns (kind, value, start, end, score)
# ---------------------------------------------------------------------------

def _title_spans(text):
    out = []
    for m in re.finditer(r"`([^`]+)`|\"([^\"]{1,80})\"", text):
        v = _clean(m.group(1) or m.group(2) or "")
        if v:
            out.append(("title", v, m.start(1) if m.group(1) else m.start(2),
                        m.end(1) if m.group(1) else m.end(2), 6.0))
    for v, s, e in _name_runs(text):
        # "Yamaha P125 piano in Berlin" is an instrument and a city: the
        # left part is a name in its own right, ranked as high as the full
        # run so a title field does not swallow the place.
        lm = re.search(r"\s+(?:in|at|on)\s+[A-Z]", v)
        if lm and len(v[:lm.start()].split()) >= 2:
            left = v[:lm.start()]
            out.append(("title", left, s, s + len(left), 1.0 + len(left.split())))
            full_score = 1.0 + len(v.split()) - 1.5
        else:
            full_score = None
        words = v.split()
        while words and words[0].lower() in _TITLE_LEAD:
            words.pop(0)
        if not words:
            continue
        v = " ".join(words)
        low = v.lower()
        if all(len(w) <= 1 or w.lower() in _NAME_TRAIL for w in words):
            continue
        if len(words) == 1 and (low in DATE_WORDS or low in _MONTHS
                               or low in MEDIA_HEADS or low in VENUE_HEADS
                               or low in WEATHER_WORDS or low in NUM_WORDS
                               or _unit_family(low)):
            continue
        before = text[:s].lower().rstrip()
        cue = 1.0 if re.search(
            r"\b(?:called|named|titled|entitled|find|get|show|see|play|watch"
            r"|read|rate|book|look(?:ing)? for|search(?:ing)? for|about)\s*$",
            before) else 0.0
        out.append(("title", v, s, e,
                    (full_score if full_score is not None
                     else 1.0 + len(words)) + cue))
    # a title after the type word and a comma/colon: "the saga, The Deep Six"
    for m in re.finditer(
            r"\b(?:%s)\s*[,:]\s*([^.!?;]{2,70})" % "|".join(MEDIA_HEADS),
            text, re.I):
        v = _clean(m.group(1))
        if v:
            out.append(("title", v, m.start(1), m.end(1), 4.0))
    # "a creative work called Hit by Love": the cue says everything after it
    # is the name, connectors included.
    for m in re.finditer(r"\b(?:called|named|titled|entitled)\s+"
                         r"([^.!?;]{2,70})", text, re.I):
        v = _clean(m.group(1))
        if v:
            out.append(("title", v, m.start(1), m.end(1), 5.0))
    return out


_NAME_CONNECT = {"of", "in", "the", "and", "at", "de", "van", "der", "da",
                 "du", "la", "le", "for", "on", "to", "a", "an", "by",
                 "from"}
_LOCATIVE = {"at", "in", "on", "from", "by", "for", "to"}

#: Sentence machinery that a capitalized run can swallow: a leading pronoun
#: or verb ("I'm at London"), a trailing clause starter ("Riga, Latvia, Can").
_NAME_LEAD = {w.lower() for w in _TITLE_LEAD} | {
    "i", "i'm", "im", "we", "you", "they", "it", "at", "in", "on", "from",
    "for", "to", "by", "with", "of",
}
_NAME_TRAIL = _NAME_LEAD | {
    "and", "or", "but", "so", "then", "also", "if", "that", "this", "these",
    "those", "is", "are", "was", "were", "do", "does", "did", "has", "have",
    "had", "will", "would", "should", "can", "could", "please", "here",
    "there", "using", "use",
}


def _strip_span_punct(value):
    """Trim a span's punctuation but keep an abbreviation's final dot."""
    v = str(value or "").strip()
    if re.search(r"(?:\b[A-Za-z]\.)+$", v):
        return v.strip(" ,;:!?")
    return v.strip(" .,;:!?")


def _trim_name(value, lead=True, trail=True):
    """Drop clause machinery from the ends of a capitalized name run."""
    words = str(value or "").split()
    if lead:
        while len(words) > 1 and words[0].lower().strip(",.") in _NAME_LEAD:
            words.pop(0)
    if trail:
        while len(words) > 1 and words[-1].lower().strip(",.") in _NAME_TRAIL:
            words.pop()
    return " ".join(words)


def _name_runs(text):
    """Capitalized name runs: connectors and determiners kept inside a name.

    "The Portrait of a Lady" is one name, not "The Portrait" plus "Lady":
    a lowercase connector or determiner between two capitalized words belongs
    to the run. Unlike a strict cap run it does not stop at the article.
    """
    toks = [(m.group(0), m.start(), m.end()) for m in
            re.finditer(r"[A-Za-z\u00c0-\u024f][\w.'&:/-]*", text)]
    out = []
    i = 0
    while i < len(toks):
        w, s, e = toks[i]
        if not w[0].isupper():
            i += 1
            continue
        words, end, j = [w], e, i + 1
        while j < len(toks):
            w2, _s2, e2 = toks[j]
            if words[-1].endswith((".", "!", "?")):
                break
            if w2[0].isupper():
                words.append(w2)
                end = e2
                j += 1
                continue
            if w2.lower() in _NAME_CONNECT:
                # A locative connector followed by a venue or a date starts
                # a new phrase, not a longer name: "The Comedian at Santikos
                # Theatres" names the comedian, while "Young at Heart"
                # keeps its at.
                if w2.lower() in _LOCATIVE:
                    ahead = " ".join(x[0].lower() for x in toks[j + 1:j + 4])
                    if re.search(r"\b(?:%s)\b" % "|".join(VENUE_HEADS),
                                 ahead) \
                            or re.search(r"\b(?:%s)\b" % _WD_RE, ahead) \
                            or re.search(r"\b(?:%s)\b" % _MONTH_RE, ahead):
                        break
                # A connector (and any determiner after it) belongs to the
                # name when a capitalized word follows: "of a Lady",
                # "at Heart", "and the Myth". Otherwise the name ends here.
                k = j
                while k < len(toks) and toks[k][0].lower() in _NAME_CONNECT:
                    k += 1
                if k < len(toks) and toks[k][0][0].isupper():
                    words.extend(t[0] for t in toks[j:k + 1])
                    end = toks[k][2]
                    j = k + 1
                    continue
                break
            break
        v = _trim_name(" ".join(words))
        if not v:
            i = j
            continue
        start = s + text[s:end].find(v) if v in text[s:end] else s
        if not (len(words) == 1 and start == 0):
            out.append((v, start, start + len(v)))
        i = j
    # longest first so a contained piece is dropped
    out.sort(key=lambda x: -(x[2] - x[1]))
    keep = []
    for v, s, e in out:
        if any(s >= s2 and e <= e2 and (s, e) != (s2, e2)
               for _v2, s2, e2 in out):
            continue
        keep.append((v, s, e))
    keep.sort(key=lambda x: x[1])
    return keep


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


def _sort_spans(text):
    out = []
    for m in re.finditer(r"\b(%s)\b" % "|".join(SUPERLATIVES), text, re.I):
        out.append(("sort", m.group(1).lower(), m.start(1), m.end(1), 1.0))
    return out


def _year_spans(text):
    return [("year", m.group(1), m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b((?:19|20)\d{2})\b", text)]


def _condition_spans(text):
    out = []
    for m in re.finditer(r"\b(%s)\b" % "|".join(WEATHER_WORDS), text, re.I):
        w = m.group(1).lower()
        kind = "temperature" if w in ("cold", "hot", "warm", "cool",
                                      "freezing") else "condition"
        out.append((kind, w, m.start(1), m.end(1), 1.0))
    # A relative clause after "that/which" is the condition a result must
    # meet: "a restaurant that opens on Sundays".
    for m in re.finditer(
            r"\b(?:that|which)\s+((?:is|are|has|have|serves?|offers?|opens?"
            r"|closes?|allows?|requires?|accepts?|includes?|provides?"
            r"|supports?|works?)\b[^.;,]{1,60})", text, re.I):
        v = m.group(1).strip()
        if v:
            out.append(("condition", v, m.start(1), m.end(1),
                        2.0 + len(v.split())))
    return out


def _money_spans(text):
    out = []
    for m in re.finditer(
            r"\$\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:dollars?|euros?"
            r"|bucks?|pounds?|usd|eur)", text, re.I):
        out.append(("money", m.group(0), m.start(), m.end(), 2.0))
    return out


def _series_spans(text):
    return [("series", m.group(1).lower(), m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b(series|trilogy|sequel|saga)\b",
                                 text, re.I)]


def _bool_spans(text):
    return [("bool", m.group(1).lower() in ("yes", "true", "on"),
             m.start(1), m.end(1), 1.0)
            for m in re.finditer(r"\b(yes|no|true|false|on|off)\b",
                                 text, re.I)]


_TOPIC_STOP = frozenset("""
group people person data information details related behavior behaviour
""".split())


def _topic_spans(text):
    """Subject and activity phrases: "about psychology", "who like jogging"."""
    out = []
    for m in re.finditer(
            r"\b(?:about|related to|regarding|concerning"
            r"|on the topic of|interested in)\s+", text, re.I):
        tail = text[m.end():]
        words = []
        end = m.end()
        for wm in re.finditer(r"[^\W_][\w'-]*", tail):
            w = wm.group(0)
            lw = w.lower()
            if lw in {"the", "a", "an"} and not words:
                continue
            if words and (lw in _TOPIC_STOP or lw in {
                    "and", "or", "with", "in", "from", "for", "to", "of",
                    "related", "past", "next", "this", "that", "which"}):
                break
            words.append(w)
            end = m.end() + wm.end()
            if len(words) >= 3:
                break
        if words:
            out.append(("topic", " ".join(words), m.end(), end,
                        2.0 + len(words)))
    for m in re.finditer(
            r"\b(?:who|people who|someone who|anyone who)\s+"
            r"(?:like|likes|love|loves|enjoy|enjoys|are into|is into)\s+"
            r"([A-Za-z][\w-]*)", text, re.I):
        out.append(("hobby", m.group(1), m.start(1), m.end(1), 3.0))
    return out


def type_value(field, text):
    """The modifier phrase before a *_type field's head noun.

    "Thai food" for food_type, "single room" for room_type, "theft crimes"
    for crime_type: the head noun names the category and the words before
    it are the category itself. General English heads, not one dataset.
    """
    base = re.sub(r"_(?:type|kind|category|genre)$", "", field.lower())
    if not base or base == field.lower():
        return None
    head = base.split("_")[-1]
    if len(head) < 3:
        return None
    heads = {head, head + "s", head + "es"}
    for hm in re.finditer(r"\b(?:%s)\b" % "|".join(
            re.escape(h) for h in sorted(heads, key=len, reverse=True)),
            text, re.I):
        words = [(m.group(0), m.start()) for m in re.finditer(
            r"[^\W_][\w.'-]*", text[:hm.start()])]
        mods = []
        for w, _pos in reversed(words[-3:]):
            lw = w.lower()
            if lw in _NP_BREAK or lw in {
                    "the", "a", "an", "my", "your", "our", "their", "this",
                    "that", "these", "those", "of", "for", "in", "on", "at",
                    "to", "from", "with", "and", "or", "about",
                    "offering", "serving", "including", "featuring",
                    "using", "based", "made"}:
                break
            mods.insert(0, w)
            if len(mods) >= 2:
                break
        while mods and mods[0].lower() in _TITLE_LEAD:
            mods.pop(0)
        if mods:
            return " ".join(mods)
    return None


def _code_spans(text):
    """Code-like spans: backticked text and bare identifiers.

    BFCL-style requests name their arguments as code (``mapController``,
    ``user_input_field``, ``React.createContext()``).  A backticked span is
    the sentence's own quotation and scores highest; a bare identifier is
    weaker but still a typed span (camelCase, dotted path, snake_case with a
    digit, or a call with parentheses).
    """
    out = []
    for m in re.finditer(r"`([^`\n]{1,120})`", text):
        v = _clean(m.group(1))
        if v:
            out.append(("code", v, m.start(1), m.end(1),
                        4.0 + min(len(v.split()), 3),
                        {"src": "backtick"}))
    # single-quoted spans, read as a scanner rather than a regex: a SQL
    # argument quotes a word inside itself ('... WHERE s = 'active''), and
    # a doubled quote is an escaped one ('O''Brien').  A plain regex stops
    # at the inner quote and loses the tail of the value.
    for m in re.finditer(r"'", text):
        start = m.start()
        if start and not (text[start - 1].isspace()
                          or text[start - 1] in "([{:=,"):
            continue  # an apostrophe in a word, or the close of a span
        end = start + 1
        while end < len(text):
            q = text.find("'", end)
            if q < 0:
                break
            if q + 1 < len(text) and text[q + 1] == "'":
                end = q + 2
                continue
            inner = re.match(r"[A-Za-z0-9_][\w .:/-]{0,40}'", text[q + 1:])
            if inner:
                end = q + 1 + inner.end()
                continue
            end = q + 1
            break
        v = _clean(text[start + 1:end - 1].replace("''", "'")) \
            if end > start + 1 else ""
        if v:
            out.append(("code", v, start + 1, end - 1,
                        4.0 + min(len(v.split()), 3), {"src": "quote"}))
    ident = re.compile(
        r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
        r"(?:\(\))?\b"
        r"|\b[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b"
        r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
        r"|\b[A-Za-z_][A-Za-z0-9_]*\(\)")
    for m in ident.finditer(text):
        v = m.group(0)
        out.append(("code", v, m.start(), m.end(), 2.0))
    # one span per text: an inner quoted fragment is part of the longer span
    # the scanner already read, and an identifier inside quotes is the same
    # value twice.
    uniq, seen = [], set()
    for cand in out:
        sig = (cand[0], cand[1], cand[2], cand[3], cand[4])
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(cand)
    kept = []
    for cand in sorted(uniq, key=lambda c: (-(c[3] - c[2]), c[2])):
        if any(k[2] <= cand[2] and cand[3] <= k[3] and k != cand
               for k in kept):
            continue
        kept.append(cand)
    return sorted(kept, key=lambda c: (c[2], c[3]))


def _kv_spans(text):
    """``key=value`` / ``key: value`` pairs: the key is the field's own name."""
    out = []
    for m in re.finditer(
            r"\b([A-Za-z_][\w .-]{0,30}?)\s*(?:=|:)\s*"
            r"([^\s,;]+|\"[^\"]*\"|'[^']*')", text):
        key = m.group(1).strip()
        val = m.group(2).strip().strip("'\"")
        if not key or not val:
            continue
        out.append(("kv", val, m.start(2), m.end(2),
                    2.0 + min(len(key.split()), 3), key))
    return out


def _range_spans(text):
    """The two ends of "from X to Y" / "between X and Y" as typed spans."""
    out = []
    for m in re.finditer(
            r"\bfrom\s+([^,;.!?\n]{1,60}?)\s+to\s+([^,;.!?\n]{1,60})",
            text, re.I):
        out.append(("range_from", _clean(m.group(1)), m.start(1),
                    m.end(1), 3.0))
        out.append(("range_to", _clean(m.group(2)), m.start(2),
                    m.end(2), 3.0))
        out.extend(_range_pair(m.group(1), m.group(2), m.start(0), m.end(0)))
    for m in re.finditer(
            r"\bbetween\s+([^,;.!?\n]{1,60}?)\s+and\s+([^,;.!?\n]{1,60})",
            text, re.I):
        out.append(("range_from", _clean(m.group(1)), m.start(1),
                    m.end(1), 3.0))
        out.append(("range_to", _clean(m.group(2)), m.start(2),
                    m.end(2), 3.0))
        out.extend(_range_pair(m.group(1), m.group(2), m.start(0), m.end(0)))
    for m in re.finditer(
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?\s*"
            r"(?:to|and|-|–)\s*"
            r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?", text):
        lo = _scaled_number(m.group(1), m.group(2))
        hi = _scaled_number(m.group(3), m.group(4))
        if lo is not None and hi is not None:
            out.append(("range_list", [lo, hi], m.start(), m.end(), 4.0))
            out.append(("range_obj", {"min": lo, "max": hi}, m.start(),
                        m.end(), 4.0))
    return out


def _range_pair(left, right, start, end):
    """A numeric range as a list and as a min/max object.

    "from x=1 to x=3" states the ends of an interval: an array argument wants
    [1, 3] and an object argument wants {"min": 1, "max": 3}.  The figure is
    the last number on each side, so the parameter name in "x=1" does not
    become the value.
    """
    out = []
    def last_number(side):
        nums = re.findall(r"-?\d+(?:\.\d+)?", side)
        return float(nums[-1]) if nums else None
    lo, hi = last_number(left), last_number(right)
    if lo is None or hi is None:
        return out
    lo = int(lo) if lo.is_integer() else lo
    hi = int(hi) if hi.is_integer() else hi
    out.append(("range_list", [lo, hi], start, end, 3.5))
    out.append(("range_obj", {"min": lo, "max": hi}, start, end, 3.5))
    return out


def _list_spans(text):
    """Enumerations stated in the sentence: "completed or failed", "a, b, c".

    A list is one candidate whose value is the sequence of items, so an
    array field binds the whole enumeration instead of one member of it.
    Only clearly delimited runs are read: quoted items joined by a
    conjunction, or a colon-introduced comma list.
    """
    out = []
    for m in re.finditer(
            r"(?:'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|\b([\w.-]{1,40})\b)"
            r"(?:\s*(?:,|/|or|and)\s*"
            r"(?:'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|\b([\w.-]{1,40})\b))+",
            text):
        head = text[:m.start()]
        if head.count("{") > head.count("}") \
                or head.count("[") > head.count("]"):
            continue  # inside a literal: the literal reader owns it
        items = []
        for part in re.finditer(
                r"'([^'\n]{1,60})'|\"([^\"\n]{1,60})\"|([\w.-]{1,40})",
                m.group(0)):
            item = next(g for g in part.groups() if g is not None)
            if item.lower() not in ("and", "or"):
                items.append(item)
        if len(items) >= 2:
            while items and items[-1].lower() in _LIST_STOP:
                items.pop()
            if len(items) >= 2:
                start = text.find(items[0], m.start())
                end = text.find(items[-1], start) + len(items[-1])
                out.append(("list", items, start, end, 2.0 + len(items)))
    for m in re.finditer(r":\s*([^.;!?\n]{3,120})", text):
        # a colon inside a dict literal belongs to the literal reader, not
        # to an enumeration: {'math': 90, 'science': 75}
        head = text[:m.start()]
        if head.count("{") > head.count("}") or head.count("[") > head.count("]"):
            continue
        chunk = m.group(1)
        items = [p.strip(" '\"") for p in re.split(r",\s*|\s+and\s+|\s+or\s+",
                                                    chunk) if p.strip(" '\"")]
        while items and items[-1].lower() in _LIST_STOP:
            items.pop()
        if len(items) >= 2 and all(len(p.split()) <= 4 for p in items):
            out.append(("list", items, m.start(1), m.end(1), 2.0 + len(items)))
    return out


_LIST_STOP = {"can", "could", "would", "will", "i", "we", "you", "the",
              "a", "an", "with", "and", "or", "in", "on", "at", "for", "to",
              "of", "by", "from", "is", "are", "do", "does", "please"}

#: Words that follow a figure as grammar, not as its unit ("3 at most").
_UNIT_STOP = _LIST_STOP | {
    "as", "that", "which", "who", "this", "those", "these", "it", "its",
    "was", "were", "has", "have", "had", "if", "so", "than", "per", "each",
    "am", "pm", "more", "less", "times", "x",
}


def _number_spans(text):
    """Every figure with its unit, plus clock times as 24-hour numbers.

    "11 PM" is the number 23 for an hours field, and "5 ft" is the number 5
    with the unit candidate "ft" beside it; the binder's base-type filter
    decides which field may take which.
    """
    out = []
    for m in re.finditer(r"(?<![\w.^])-?(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*"
                         r"([A-Za-z%\u00b0\u00b5]{0,12})\b", text):
        raw = m.group(1)
        num = float(raw) if "." in raw else int(raw)
        sign = -1 if m.group(0).lstrip().startswith("-") else 1
        num = num * sign
        unit = (m.group(2) or "").strip()
        # Every number is a number span, but only a word the unit lexicon
        # knows is its unit: "3 meters apart" has one, "2020 Addison" does
        # not and must not turn the street name into a unit argument.
        known = bool(unit) and (_unit_family(unit) is not None
                               or _unit_factor(unit) is not None)
        out.append(("number", num, m.start(1), m.end(1), 1.0,
                    {"unit": unit} if known else None))
        # A word the lexicon does not know can still be the sentence's unit
        # ("10 units"): a lowercase word after a figure is a weak unit span,
        # while a capitalized one ("2020 Addison") is a name, and a function
        # word ("3 at most") is grammar.
        plausible = (bool(unit) and unit.isalpha() and unit.islower()
                     and unit.lower() not in _UNIT_STOP
                     and unit.lower() not in ("st", "nd", "rd", "th"))
        if known or plausible:
            # the unit is tied to the figure it follows: a unit argument
            # takes "cm" from "5cm" before an unrelated word that also
            # happens to be a unit ("the second circle").
            out.append(("unit", unit, m.end(1), m.end(2),
                        1.5 if known else 0.6,
                        {"for_number": num, "number_start": m.start(1),
                         "number_end": m.end(1)}))
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)\b",
                         text, re.I):
        hour = int(m.group(1)) % 12
        if m.group(3).lower().startswith("p"):
            hour += 12
        out.append(("number", hour, m.start(), m.end(), 2.0,
                    {"clock": m.group(3).lower()}))
    return out

_READERS = (_title_spans, _type_spans, _select_spans, _artist_spans,
            _service_spans, _playlist_spans, _party_spans, _rating_spans,
            _temporal_spans, _place_spans, _spatial_spans, _venue_spans,
            _sort_spans, _year_spans, _condition_spans, _money_spans,
            _series_spans, _bool_spans, _topic_spans, _code_spans,
            _kv_spans, _range_spans, _list_spans, _number_spans,
            *EXTRA_READERS)


# ---------------------------------------------------------------------------
# field semantics -> accepted span kinds (priority order)
# ---------------------------------------------------------------------------

_TAGS = {
    "temporal": ("time", "date", "day", "timerange", "hour", "minute",
                 "month", "duration", "when", "start", "end", "since"),
    "party": ("party", "guest", "people", "person", "persons", "diners",
              "size", "group"),
    "rating": ("rating", "score", "star", "grade", "rank"),
    "place": ("city", "country", "state", "province", "region", "address",
              "location", "place", "poi", "landmark", "park", "origin",
              "destination", "geographic", "venue"),
    "person": ("person", "artist", "author", "singer", "band",
               "who", "performer", "actor", "director"),
    "owner": ("owner", "possessive"),
    "title": ("title", "name", "track", "album", "movie", "playlist",
              "entity", "object", "work", "book", "show", "song"),
    "type": ("type", "kind", "category", "genre", "cuisine", "dish",
             "medium", "select"),
    "service": ("service", "platform", "provider", "app", "source"),
    "sort": ("sort", "order", "rank", "quality"),
    "spatial": ("spatial", "relation", "distance", "near", "proximity"),
    "condition": ("condition", "weather", "forecast"),
    "temperature": ("temperature", "temp"),
    "money": ("price", "cost", "amount", "budget", "fee", "total", "money",
              "payment", "salary", "spent"),
    "unit": ("unit",),
    "year": ("year",),
    "series": ("series", "part"),
    "bool": ("required", "enabled", "flag"),
}


def _field_tags(field, base, anchor, meta):
    """Semantic tags of one field, from its name first, anchor/description next."""
    name = field.lower()
    ntok = set(re.findall(r"[a-z]+", name.replace("_", " ")))
    atok = set(re.findall(r"[a-z]+", anchor.replace("_", " ")))
    tags = set()
    # a type/select slot holds a category, never a proper name: "object_type"
    # is "TV show", not the title "TV"
    type_shape = bool(ntok & {"type", "select", "kind", "category", "genre"})
    if ntok & set(_TAGS["party"]):
        tags.add("party")
    if ntok & set(_TAGS["rating"]):
        tags.add("rating")
    if "rating" in tags and ntok & {"best", "max", "maximum", "scale",
                                     "denominator"}:
        # best_rating is the scale a score is out of ("four out of 6"),
        # not another reading of the score itself.
        tags.add("rating_den")
    if ntok & set(_TAGS["temporal"]) or (atok & set(_TAGS["temporal"])
                                        and not ntok & set(_TAGS["party"])):
        tags.add("temporal")
    if ntok & set(_TAGS["place"]) or atok & set(_TAGS["place"]):
        tags.add("place")
    if ntok & set(_TAGS["person"]):
        tags.add("person")
    if ntok & set(_TAGS["owner"]):
        tags.add("owner")
    if not type_shape and (ntok & set(_TAGS["title"])
                           or anchor.lower() in _TAGS["title"]):
        tags.add("title")
    if ntok & set(_TAGS["type"]):
        tags.add("type")
    if ntok & {"item", "music", "media", "track", "song", "movie", "show",
               "book", "series", "saga", "video", "podcast", "episode",
               "station", "playlist"}:
        tags.add("media")
    if "select" in ntok:
        tags.add("select")
    if ntok & {"cuisine", "dish", "food", "diet", "served"}:
        tags.add("cuisine")
    if ntok & {"facility", "amenity", "feature"}:
        tags.add("facility")
    if ntok & {"restaurant", "venue", "bar", "hotel", "cinema", "theater",
               "theatre"}:
        tags.add("venue")
    if ntok & set(_TAGS["service"]):
        tags.add("service")
    if ntok & set(_TAGS["sort"]):
        tags.add("sort")
    if ntok & set(_TAGS["spatial"]):
        tags.add("spatial")
    if ntok & set(_TAGS["condition"]):
        tags.add("condition")
    if ntok & set(_TAGS["temperature"]):
        tags.add("temperature")
    if ntok & set(_TAGS["money"]) or base == "money":
        tags.add("money")
    if ntok & set(_TAGS["unit"]):
        tags.add("unit")
    if ntok & set(_TAGS["year"]) or anchor == "year":
        tags.add("year")
    if ntok & set(_TAGS["series"]):
        tags.add("series")
    if ntok & {"topic", "subject", "theme", "hobby", "activity",
               "interest"}:
        tags.add("topic")
    if ntok & set(_TAGS["bool"]) or base == "boolean":
        tags.add("bool")
    if base == "number" and not tags:
        tags.add("number")
    return tags


_ACCEPT = {
    "owner": ("owner",),
    "select": ("select",),
    "temporal": ("temporal", "month", "date"),
    "party": ("party_desc", "party_num", "number"),
    "rating": ("rating_num", "rating_den", "unit"),
    "rating_den": ("rating_den", "rating_num", "unit"),
    "place": ("place", "place_city", "place_state", "address"),
    "person": ("artist", "title"),
    "title": ("title", "type", "playlist"),
    "media": ("type",),
    "type": ("type", "venue", "series", "select", "format"),
    "cuisine": ("cuisine", "venue", "type"),
    "facility": ("cuisine", "venue", "type"),
    "venue": ("venue", "type", "cuisine"),
    "service": ("service", "artist"),
    "sort": ("sort",),
    "spatial": ("spatial",),
    "condition": ("condition",),
    "temperature": ("temperature", "condition"),
    "money": ("money", "number"),
    "unit": ("unit",),
    "year": ("year", "number"),
    "series": ("series", "type"),
    "topic": ("topic", "hobby"),
    "bool": ("bool",),
    "number": ("number", "party_num", "rating_num", "year"),
}


def _accept_kinds(tags):
    out = []
    for tag in ("owner", "select", "party", "rating_den", "rating",
                "temporal", "place", "person", "title", "media",
                "venue", "type", "cuisine", "facility", "service", "sort",
                "spatial", "condition", "topic",
                "temperature", "money", "unit", "year", "series", "bool",
                "number"):
        if tag in tags:
            for k in _ACCEPT[tag]:
                if k not in out:
                    out.append(k)
    return out


def _span_candidates(text):
    """Every typed span as ``(kind, value, start, end, score)``, reader order."""
    cands = []
    for reader in _READERS:
        try:
            cands.extend(reader(text))
        except (re.error, ValueError):
            continue
    return cands


def typed_candidates(text):
    """The sentence's spans as typed candidate dicts for the binder."""
    out = []
    for span in _span_candidates(text):
        k, v, s, e, sc = span[:5]
        if v in (None, "", [], {}):
            continue
        cand = {"kind": k, "value": v, "start": int(s), "end": int(e),
                "score": float(sc)}
        if len(span) > 5 and span[5]:
            if isinstance(span[5], dict):
                cand.update(span[5])
            else:
                cand["key"] = span[5]
        out.append(cand)
    # the same value twice from one reader ("four" and "four people") is
    # one reading: keep the longer span, which carries more of the sentence.
    kept = []
    for cand in sorted(out, key=lambda c: (-(c["end"] - c["start"]),
                                          c["start"])):
        if any(k["kind"] == cand["kind"] and k["value"] == cand["value"]
               and k["start"] <= cand["start"] and cand["end"] <= k["end"]
               for k in kept):
            continue
        kept.append(cand)
    return sorted(kept, key=lambda c: (c["start"], c["end"]))


#: Spans any string field may take when its own name says nothing about the
#: value.  A field with no semantic tag would otherwise never bind at all,
#: which is the common case for a general API's argument names
#: ("controller", "parent", "monitor"): the sentence still states a value.
_GENERIC_ACCEPT = {
    "value": ("code", "joined", "attribute", "title", "enum", "kv", "list",
              "literal", "range_list", "range_obj", "number", "bool"),
    "number": ("number", "year", "unit", "kv", "percent"),
    "boolean": ("bool", "enum"),
    "keyword": ("code", "title", "enum"),
}

#: Kinds a typed reader produced for a meaning, not just a shape: they can
#: stand for an optional argument without the argument's anchor in the text.
_SEMANTIC_KINDS = frozenset({
    "place", "place_city", "place_state", "address", "temporal", "date",
    "time", "month", "party_num", "money", "year", "rating_num",
    "rating_den", "condition", "temperature", "spatial", "cuisine", "venue",
    "service", "series", "topic", "hobby", "artist", "playlist", "owner",
    "bool", "type", "select", "format", "percent", "attribute",
})

#: Field-name words that name one end of a range.
_FROM_WORDS = frozenset({"start", "from", "origin", "source", "begin", "first",
                        "min", "minimum", "lower", "left", "src", "input"})
_TO_WORDS = frozenset({"end", "to", "destination", "target", "last", "finish",
                      "max", "maximum", "upper", "right", "dst", "output"})


def _dedupe(seq):
    out = []
    for item in seq:
        if item not in out:
            out.append(item)
    return out


def bind_typed(engine, t, out, text):
    """Fill empty fields from typed spans, recording refusals as abstentions."""
    fields = [(f, ft) for f, ft in (t.get("fields") or {}).items()
              if "@" in ft]
    if not fields:
        return None
    meta = t.get("field_meta") or {}
    has_schema = isinstance(t.get("parameters"), dict)
    params = (t.get("parameters") or {}) if has_schema else {}
    props = params.get("properties") or {}
    required = {str(x) for x in (params.get("required") or [])}
    if not has_schema:
        # a registry tool with no JSON Schema declares every field it reads.
        required = {f for f, _ft in fields}

    def prop_meta(field):
        """The JSON Schema property behind a field ("arg_x" is reserved x)."""
        m = props.get(field)
        if m is None and str(field).startswith("arg_"):
            m = props.get(str(field)[4:])
        own = meta.get(field) if isinstance(meta, dict) else None
        merged = dict(m or {})
        if isinstance(own, dict):
            merged.update(own)
        return merged

    accept, anchor_of, base_of = {}, {}, {}
    for f, ft in fields:
        base, anchor = ft.split("@", 1)
        pm = prop_meta(f)
        tags = _field_tags(f, base, anchor, pm)
        # an explicit quotation or a declared enum member is what the
        # sentence said, so it is read before a shape-based guess.
        lead = ("enum",)
        if "place" in tags:
            # a typed place ("Boston, MA") is a better location reading than
            # a bare identifier the code reader found inside it ("D.C").
            lead += ("place", "place_city", "place_state", "address")
        lead += ("code",)
        accept[f] = _dedupe(
            lead
            + tuple(_accept_kinds(tags))
            + tuple(_GENERIC_ACCEPT.get(base, ())))
        ntok = set(re.findall(r"[a-z]+", f.lower().replace("_", " ")))
        if ntok & _FROM_WORDS:
            accept[f] = _dedupe(("range_from",) + tuple(accept[f]))
        if ntok & _TO_WORDS:
            accept[f] = _dedupe(("range_to",) + tuple(accept[f]))
        if pm.get("enum"):
            accept[f] = _dedupe(("enum",) + tuple(accept[f]))
        if "unit" in tags and not _measure_system(pm):
            # a unit argument holds the unit itself, not a name that
            # happens to contain it ("Hyderabad in Fahrenheit"); a unit
            # that names a measurement system ("metric") is not a unit word.
            accept[f] = _dedupe(("unit",) + tuple(accept[f]))
        if _wants_fraction(f, anchor):
            # a confidence or a rate is written as a percentage but stored
            # as a fraction: the percent span is its exact reading.
            accept[f] = _dedupe(("percent",) + tuple(accept[f]))
        anchor_of[f] = anchor
        base_of[f] = base

    cands = typed_candidates(text)
    # A declared enum value stated in the sentence is the strongest possible
    # evidence for that field: it is the field's own closed set.
    for f, _ft in fields:
        pm = prop_meta(f)
        for value in pm.get("enum") or ():
            # a plural is the same member: "porters" states "porter".
            tail = r"(?:s|es)?" if str(value).isalpha() else ""
            for m in re.finditer(r"(?<![\w])%s%s(?![\w])"
                                 % (re.escape(str(value)), tail), text, re.I):
                cands.append({"kind": "enum", "value": value,
                              "start": m.start(), "end": m.end(),
                              "score": 3.0, "field": f})

    def compatible(field, cand):
        pm = prop_meta(field)
        if cand.get("kind") == "enum":
            owner = cand.get("field")
            return owner in (None, field) and _value_fits_base(
                cand.get("value"), base_of.get(field), pm)
        if cand.get("kind") in ("kv", "attribute"):
            key = set(re.findall(r"[a-z]+", str(cand.get("key") or "").lower()))
            words = set(re.findall(
                r"[a-z]+", (field + " " + anchor_of.get(field, "")).lower()))
            if key and not (key & words):
                return False
        declared = str(pm.get("type") or "").lower()
        if declared in ("array", "list", "tuple", "object", "dict"):
            # a structured parameter takes a structured candidate: a scalar
            # bound here would be wrapped into a list the request never
            # stated, so it is refused instead.
            return isinstance(cand.get("value"), (list, dict))
        if not _value_fits_base(cand.get("value"), base_of.get(field), pm):
            return False
        if cand.get("kind") == "number":
            val = cand.get("value")
            if "place" in _field_tags(field, base_of.get(field, "value"),
                                      anchor_of.get(field, ""), pm):
                # a location is a name, not a stray figure: "in /08/16"
                # states a date, not a place called 8.
                return False
            if ("date" in field.lower()
                    or base_of.get(field) == "date") \
                    and not (isinstance(val, (int, float))
                             and 1000 <= float(val) <= 2999):
                return False
        if field not in required and base_of.get(field) == "number" \
                and not strong(cand) and not anchor_ok(field, cand):
            # A bare figure is the easiest argument to invent: it is evidence
            # for no parameter in particular.  A numeric optional argument is
            # therefore bound only when the request names it (its anchor or
            # its own name words) or states it as an enum/quotation.
            return False
        return True

    def mentioned(field):
        """Whether the request names this argument or its anchor."""
        words = {w for w in re.findall(r"[a-z]+", field.lower())
                 if len(w) >= 3}
        words |= {w for w in re.findall(
            r"[a-z]+", str(anchor_of.get(field) or "").lower()) if len(w) >= 3}
        return any(re.search(r"\b%s\b" % re.escape(w), text, re.I)
                   for w in words)

    def anchor_ok(field, cand):
        evidence = getattr(engine, "_anchor_evidence", None)
        got = 0.0
        if evidence:
            got = evidence(anchor_of.get(field, ""), text,
                           cand.get("start") or 0, cand.get("end") or 0)
        if got:
            return got
        if mentioned(field):
            # the field's own name is the argument's other spelling
            return 0.5
        # For a field that names one end of a range, the sentence's order is
        # evidence: the first stated value is the source, the last the
        # destination.  It only breaks ties; it never invents a value.
        ntok = set(re.findall(r"[a-z]+", field.lower()))
        pos = (cand.get("start") or 0) / max(1, len(text))
        if ntok & _FROM_WORDS:
            return 0.4 * (1.0 - pos)
        if ntok & _TO_WORDS:
            return 0.4 * pos
        return 0.0

    def strong(cand):
        """Evidence strong enough to correct an earlier guess.

        A declared enum member is the field's own closed set, and a quoted
        or backticked span is the sentence's explicit quotation.  A bare
        capitalized run is not: it is as likely to be another argument's
        value as this field's.
        """
        return (cand.get("kind") == "enum"
                or (cand.get("kind") == "code"
                    and cand.get("src") in ("backtick", "quote")))

    def strong_optional(cand):
        """Evidence that may bind an optional field without its anchor.

        The semantic readers are typed: a venue span is a venue, a party
        number is a party size.  A bare capitalized run or identifier is not
        typed - it is any name - so it needs the field's anchor beside it.
        """
        return strong(cand) or cand.get("kind") in _SEMANTIC_KINDS

    meta_of = {f: prop_meta(f) for f, _ft in fields}

    def field_affinity(field, cand):
        base = base_of.get(field, "value")
        anchor = anchor_of.get(field, "")
        pm = meta_of.get(field) or {}
        return _field_affinity(field, base, anchor, pm, cand,
                               _field_tags(field, base, anchor, pm))

    def grounded(value):
        raw = str(value)
        if re.search(r"(?<![\w.])%s(?![\w])" % re.escape(raw), text):
            return True
        try:
            target = float(value)
        except (TypeError, ValueError):
            return False
        for m in re.finditer(r"[A-Za-z]+(?:[- ][A-Za-z]+)?", text):
            for phrase in (m.group(0), *m.group(0).split()):
                wn = word_number(phrase)
                if wn is not None and float(wn[0]) == target:
                    return True
        return False

    decisions = bind_fields(
        cands, [f for f, _ft in fields], accept,
        required=required,
        existing=out,
        anchor_ok=anchor_ok, compatible=compatible, strong=strong_optional,
        strong_correct=strong,
        affinity_fn=field_affinity,
        base_of=base_of, anchor_of=anchor_of, meta_of=meta_of,
        optional_requires_evidence=True, correct=True, grounded=grounded,
        prune_optional=(os.environ.get("REBAR_BIND_PRUNE", "1")
                        .strip().lower() in ("1", "on", "true")))

    for field, cand in (decisions.get("bindings") or {}).items():
        out[field] = cand.get("value")
    for corr in decisions.get("corrections") or []:
        # The early heuristics fill a value before the typed pass runs.  The
        # organ only corrects it when the sentence's span is clearly better
        # evidence (its own unit, a place for a location, the source
        # spelling of a name), and every correction is recorded.
        out.setdefault("_bind_overrides", []).append(corr)
    for pruned in decisions.get("pruned") or []:
        out.pop(pruned.get("field"), None)
        out.setdefault("_bind_pruned", []).append(pruned)
    abstained = decisions.get("abstained") or []
    if abstained:
        out.setdefault("_bind_abstained", []).extend(abstained)
    return decisions


def bind_missing(engine, t, out, text):
    """Fill empty anchored fields of a call tool from typed sentence spans."""
    if not text or not t.get("verbs"):
        return
    if typed_binder_on():
        return bind_typed(engine, t, out, text)
    fields = [(f, ft) for f, ft in (t.get("fields") or {}).items()
              if f not in out and "@" in ft]
    if not fields:
        return
    meta = t.get("field_meta") or {}
    cands = _span_candidates(text)
    if not cands:
        return
    used = set()
    for f, ft in fields:
        base, anchor = ft.split("@", 1)
        m = meta.get(f) if isinstance(meta, dict) else None
        tags = _field_tags(f, base, anchor, m)
        kinds = _accept_kinds(tags)
        if not kinds:
            continue
        best = None
        for k, v, s, e, sc, *_extra in cands:
            if k not in kinds:
                continue
            key = (str(v).lower(), s, e)
            rank = (kinds.index(k), -sc, key in used, s)
            if best is None or rank < best[0]:
                best = (rank, v, key)
        if best is not None:
            out[f] = best[1]
            used.add(best[2])
