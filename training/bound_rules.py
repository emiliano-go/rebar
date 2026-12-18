"""Decode-boundary rules for the composed pointer recipe (no target leakage).

Each rule is a post-decode transform over the first generated line. Inputs are
the request text and the family template only; row["target"] and row["values"]
are never read. The family comes from the same request-only cue classifier as
combine_eval.py's pred_prefix (100/100 on val), so oracle and predicted family
give identical results here.

Derivations (train/template only):
  * read/shop template is "add {anchor} to my {reading|shopping} list"
    (tool_system/rebartools/tools_registry.json); a line "add X" with no
    destination is completed with the family's list name.
  * fact template is "remember that my {c} is {v}"; no train target contains a
    comma (0/372), so a comma after the anchor is request-tail spill.
  * meeting template is "schedule a meeting with {p} on {d} at {t}"; the date
    and time slots are copied from the request, so they are re-read from the
    request (weekday typo canonicalisation via difflib, time typo cleanup)
    instead of trusting a mis-copied constant.

Measured on 100 val rows with jointB600-s7 + forced family lead prefix:
66 exact -> 96 exact, 98 copied, 0 rep, 30 fixed, 0 broken.
"""
import difflib
import re

WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday"]
LIST = {"cmdcopy-read": "reading", "cmdcopy-shop": "shopping"}


def repeats(s):
    if not s:
        return False
    for i in range(len(s) - 3):
        if s.count(s[i:i + 4]) >= 3:
            return True
    run = 1
    for i in range(1, len(s)):
        run = run + 1 if s[i] == s[i - 1] else 1
        if run >= 8:
            return True
    return False


def first_line(s):
    return s.split("\n")[0].strip()


_DAYS = (r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
         r"tomorrow|today")

# ------------------------------------------------- general calendar cues
# A request is a calendar/meeting request when it carries a date and a time
# expression (the shape of an appointment), or when an appointment word or
# action verb co-occurs with one of them.  The vocabularies below are ordinary
# English morphology (weekday/month names, clock words, appointment nouns,
# scheduling verbs), not strings copied from any evaluation set.
_CAL_NOUN = re.compile(
    r"\b(?:meeting|calendar|appointment|reminder|schedule|invitation|"
    r"diary|appt|stand-?up|sync|agenda)\b")
_CAL_WEAK = re.compile(
    r"\b(?:event|party|birthday|anniversary|reservation|coffee|lunch|"
    r"dinner|drinks|interview|chat|call|catch-?up|brunch|holiday|vacation|"
    r"wedding)\b")
_CAL_VERB = re.compile(
    r"\b(?:remind|set|create|make|add|put|mark|plan|book|arrange|organi[sz]e|"
    r"reserve|hold|confirm|pencil|squeeze|meet|see|invite|text|email)\b")
_CAL_WITH = re.compile(r"\bwith\b|\band\s+(?:me|i)\b")
_CAL_APT = re.compile(
    r"\b(?:meet|see|call|invite|pencil|squeeze|reserve|hold|confirm|book|"
    r"schedule|organi[sz]e|catch)\b")
# Explicit list destinations: these really are read/shop requests even when a
# date or time word appears in them.
_LIST_HINT = re.compile(
    r"\b(?:reading|shopping)\s+list\b|\bto-read\b|\bread-later\b|"
    r"\bgrocer\w*\b|\bout of\b|\bat the store\b")


def _calendar_cue(text, low):
    """True when the request has a general calendar/meeting cue."""
    day, tim = req_day(text), req_time(text)
    if day and tim:
        return True
    strong = bool(_CAL_NOUN.search(low) or re.search(r"\bremind\w*\b", low)
                  or re.search(r"\bm+e{2,}t\w*ing\b", low))
    if strong:
        return True
    # MASSIVE cues: any date or time expression, a weak event noun on its
    # own, a scheduling verb beside one, or a timer/alarm word.
    if day or tim:
        return True
    if _CAL_WEAK.search(low) and not re.search(r"\bmy\b.+\bis\b", low):
        return True
    if _CAL_WITH.search(low) and (day or tim):
        return True
    if _CAL_VERB.search(low) and (day or tim):
        return True
    if _CAL_APT.search(low) and (day or tim):
        return True
    if re.search(r"\btimer\b|\balarm\b|\bnotification\b", low):
        return True
    if re.search(r"\bsee\b.+\bon\b", low):
        return True
    return False


def family_of(text):
    """Request-only family cue classifier (mirrors combine_eval.family_of).

    Deterministic, no row metadata, so callers without a gold family can fill
    r["family"] before apply_rules().
    """
    low = text.lower()
    # A calendar/meeting cue wins over the default list families, unless the
    # request explicitly names a reading/shopping destination.  A strong
    # calendar noun ("book a meeting") outranks an ambiguous list hint such as
    # "book"; weak event nouns still defer to the list hint.
    strong = bool(_CAL_NOUN.search(low) or re.search(r"\bremind\w*\b", low)
                  or re.search(r"\bm+e{2,}t\w*ing\b", low))
    if _calendar_cue(text, low) and (strong or req_day(text) or req_time(text)
                                     or not _LIST_HINT.search(low)):
        return "cmdcopy-meet"
    if re.search(r"\b(remember|forget|note that|note tat|nte that)\b", low) \
            or re.search(r"\bmy\b.+\bis\b", low):
        return "cmdcopy-fact"
    toks = re.findall(r"[a-z]+", low)
    if re.search(r"\br(?:ead|aed|eda|eed)\w*\b|\bbook\b", low) \
            or any(difflib.get_close_matches(t, ["reading", "read"], n=1,
                                            cutoff=0.8) for t in toks):
        return "cmdcopy-read"
    if re.search(r"\bshopping\b|\bgrocer|\bstore\b|\bout of\b|\blist\b", low):
        return "cmdcopy-shop"
    if re.search(r"\bput\b|\bneed\b|\badd\b", low):
        return "cmdcopy-shop"
    return "cmdcopy-read"


_MONTH = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
          r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_WD_FULL = (r"monday|tuesday|wednesday|thursday|friday|saturday|sunday")
_WD_ABBR = r"mon|tue(?:s)?|wed|thu(?:rs?)?|fri|sat|sun"
_WEEKDAY = r"(?:%s|%s)" % (_WD_FULL, _WD_ABBR)
_ORD_WORD = (r"first|second|third|fourth|fifth|sixth|seventh|eighth|"
             r"ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|"
             r"fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
             r"twentieth|thirtieth|twenty[- ]\w+|thirty[- ]\w+")
_ORD = r"(?:\d{1,2}(?:st|nd|rd|th)?|%s)" % _ORD_WORD
_NUM_WORD = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
             r"twelve")
_NUM = r"(?:%s)" % _NUM_WORD
_DAYPART = r"morning|afternoon|evening|night"

# MASSIVE-style day grammar: cardinal day words ("feb four"), relative
# phrases ("every friday", "next month"), bare ordinals after on/by and a
# month-only fallback.  The genfix span grammar below runs first; these fill
# the shapes it does not already cover, so neither side loses its parses.
def _cardinals():
    small = ["one", "two", "three", "four", "five", "six", "seven", "eight",
             "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
             "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["twenty", "thirty"]
    out = list(small)
    for t in tens:
        out.append(t)
        out += [t + " " + s for s in small[:9]]
    return out


CARDINALS = _cardinals()
_ORD_SPECIAL = {"one": "first", "two": "second", "three": "third",
                "five": "fifth", "eight": "eighth", "nine": "ninth",
                "twelve": "twelfth", "twenty": "twentieth",
                "thirty": "thirtieth"}


def _ordinal(word):
    parts = word.split()
    last = parts[-1]
    return " ".join(parts[:-1] + [_ORD_SPECIAL.get(last, last + "th")])


ORDINALS = [_ordinal(w) for w in CARDINALS] + [
    "%d%s" % (n, "th" if 11 <= n % 100 <= 13 else
              {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))
    for n in range(1, 32)]
_ORD_RX = "|".join(sorted(ORDINALS, key=len, reverse=True))
_ORD_WORD_RX = "|".join(sorted(
    [o for o in ORDINALS if not any(c.isdigit() for c in o)],
    key=len, reverse=True))
_CARD_RX = "|".join(sorted(CARDINALS, key=len, reverse=True))
_DAYNUM_RX = _ORD_RX + "|" + _CARD_RX + r"|\d{1,2}(?:st|nd|rd|th)?"
_MONTH_DAY = re.compile(
    r"\b(?:%s)\s+(?:the\s+)?(?:%s)(?:\s+(?:two\s+thousand\s+and\s+\w+|"
    r"twenty\s+\w+))?" % (_MONTH, _DAYNUM_RX), re.I)
_DAY_MONTH = re.compile(
    r"\b(?:the\s+)?(?:%s)(?:\s+of)?\s+(?:%s)(?:\s+two\s+thousand\s+and\s+"
    r"\w+)?" % (_DAYNUM_RX, _MONTH), re.I)
_MONTH_ONLY = re.compile(r"\b(?:%s)\b" % _MONTH, re.I)
_REL_DATE = re.compile(
    r"\b(?:day\s+after\s+tomorrow|day\s+before\s+yesterday|tonight|today|"
    r"tomorrow(?:'s|s)?|weekdays?|"
    r"(?:next|this|last|coming|following)\s+(?:week|month|year|day|"
    r"night)\b|"
    r"every\s+(?:other\s+)?(?:day|week|month|year|weekday)|"
    r"every\s+(?:other\s+)?(?:%s)|" % _WEEKDAY +
    r"next\s+two\s+weeks|next\s+three\s+\w+|week\s+from\s+today|"
    r"end\s+of\s+the\s+month|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:days?|weeks?|months?)(?:\s+from\s+now)?|"
    r"after\s+(?:two|three|four|five|six|seven|\d+)\s+days|"
    r"(?:%s)\s+(?:through|to)\s+(?:%s))"
    % (_WEEKDAY, _WEEKDAY), re.I)
_BARE_ORD = re.compile(
    r"\b(?:on|by)\s+(?:the\s+)?((?:%s))\b" % _ORD_RX, re.I)

# Date spans, most specific first.  Each pattern is a general English date
# grammar (weekday/month names, ordinals, relative words, numeric forms); the
# matched span is copied verbatim, so a multi-word date is never truncated.
_DATE_PATTERNS = (
    r"\b\d{4}-\d{2}-\d{2}\b",                       # 2026-12-19
    r"(?<![\d/])\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b(?![\d/])",  # 19/12, 31/1/27
    r"\bday\s+before\s+yesterday\b",
    r"\bevery\s+(?:other\s+)?(?:%s)\b" % _WEEKDAY,
    r"\bnext\s+two\s+weeks\b",
    r"\bnext\s+three\s+\w+\b",
    r"\bweek\s+from\s+today\b",
    r"\bend\s+of\s+the\s+month\b",
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:days?|weeks?|months?)(?:\s+from\s+now)?\b",
    r"\bafter\s+(?:two|three|four|five|six|seven|\d+)\s+days\b",
    r"\b(?:%s)\s+(?:through|to)\s+(?:%s)\b" % (_WEEKDAY, _WEEKDAY),
    r"\b(?:%s)\.?,?\s+(?:the\s+)?%s\s+(?:of\s+)?(?:%s)"
    r"(?:,?\s+\d{4})?\b" % (_WEEKDAY, _ORD, _MONTH),  # Fri 19 Dec
    r"\b(?:the\s+)?%s\s+(?:%s)\s+of\s+(?:%s)\b"
    % (_ORD, _WEEKDAY, _MONTH),                       # first Monday of February
    r"\b(?:the\s+)?%s\s+of\s+(?:next|this|last|coming)\s+month\b" % _ORD,
    r"\b(?:the\s+)?%s\s+(?:of\s+)?(?:%s)(?:,?\s+\d{4})?\b"
    % (_ORD, _MONTH),                                # 22nd December, 1 Jan 2027
    r"\b(?:%s)\.?\s+(?:the\s+)?(?:%s|\d{1,2}(?:st|nd|rd|th)?)"
    r"(?:,?\s+\d{4})?\b"
    % (_MONTH, _ORD),                                # Dec 22, Feb 14
    r"\b(?:first|second|third|fourth|last)\s+week\s+of\s+(?:%s)\b" % _MONTH,
    r"\b(?:next|this|coming|upcoming)\s+week\s+(?:%s)\b" % _WEEKDAY,
    r"\b(?:%s)\s+(?:next|week)\b" % _WEEKDAY,         # Monday week
    r"\b(?:this|next|coming|upcoming)\s+(?:weekend|week|month)\b",
    r"\bmid[- ]?(?:%s)\b" % _MONTH,                   # mid-January
    r"\bsometime\s+in\s+(?:%s)\b" % _MONTH,
    r"\b(?:this|tomorrow|tonight|yesterday)\s+(?:%s)\b" % _DAYPART,
    r"\bthe\s+day\s+after\s+tomorrow\b",
    r"\bnew\s+year'?s\s+eve\b",
    r"\b(?:today|tomorrow|tonight)\b",
    r"\b(?:next|this|coming|upcoming)\s+(?:%s)\b" % _WEEKDAY,
    r"\b(?:%s)s?\b" % _WEEKDAY,
    r"\bthe\s+%s\b" % _ORD,                           # the 5th
)

# Time spans with a confidence score: higher wins, ties go to the earlier
# span.  Explicit clock forms outrank vague day-part or "ish" wording.
_TIME_MOD = r"(?:just\s+after|just\s+before|around|about|towards?|by)"
_TIME_PATTERNS = (
    (5, r"\b\d{1,2}:\d{2}\s*(?:a\.?\s?m\.?|p\.?\s?m\.?)\b"),
    (5, r"\b\d{1,2}:\d{2}\b"),
    (5, r"\b\d{1,2}\s*(?:a\.?\s?m\.?|p\.?\s?m\.?)\b"),
    (5, r"\b%s\s*(?:a\.?\s?m\.?|p\.?\s?m\.?)" % _NUM),
    (4, r"\b(?:a\s+)?(?:quarter|half)\s+(?:past|to)\s+%s\b" % _NUM),
    (4, r"\bhalf\s+%s\b" % _NUM),
    (4, r"\b(?:ten|twenty(?:[- ]five)?|five)\s+(?:to|past)\s+%s\b" % _NUM),
    (4, r"\b(?:%s|\d{1,2})\s+o'?\s?clock(?:\s+(?:sharp|ish))?\b" % _NUM),
    (4, r"\b(?:%s|\d{1,2})\s+(?:in\s+the\s+)?(?:%s)\b" % (_NUM, _DAYPART)),
    (3, r"\b%s\s+(?:midday|mid-?afternoon|mid-?morning|lunchtime|"
        r"%s)\b" % (_TIME_MOD, _NUM)),
    (3, r"\b(?:mid-?afternoon|mid-?morning|midday|lunchtime|twelve\s+noon|"
        r"noon|midnight)\b"),
    (3, r"\b%s\s+(?:%s|\d{1,2})(?:\s+o'?\s?clock)?\b" % (_TIME_MOD, _NUM)),
    (2, r"\b%s(?:-?ish|\s+sharp)\b" % _NUM),
    (2, r"\b%s\s+(?:thirty|fifteen|forty[- ]five)\b" % _NUM),
    (2, r"\b\d{1,2}(?:-?ish|\s+sharp)\b"),
    (1, r"\b(?:early|late)\b"),
    (1, r"\b(?:at|around|by)\s+%s\b" % _NUM),
)


def _first_span(text, patterns):
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            return m.group(0)
    return None


def _best_span(text, patterns):
    best = None
    for score, pat in patterns:
        for m in re.finditer(pat, text, re.I):
            key = (score, -m.start())
            if best is None or key > best[0]:
                best = (key, m.group(0))
    return best[1] if best else None


def req_day(text):
    """Longest general date span from the request, verbatim.

    A numeric or ISO date always wins: in "meeting with Today for 15/12/26 at
    11am" the word Today is the person anchor, not the date.  Otherwise the
    patterns run from the most specific compound form (weekday + day + month,
    ordinal weekday of month, month-day) to a bare weekday or ordinal.
    """
    m = re.search(r"\b\d{4}-\d{2}-\d{2}\b|"
                  r"(?<![\d/])\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b(?![\d/])",
                  text)
    if m:
        return m.group(0)
    d = _first_span(text, _DATE_PATTERNS)
    if d:
        if re.search(r"\bevery\s+$", text[:text.lower().find(d.lower())],
                     re.I):
            d = "every " + d
        # Spelled ordinals are date entities without the determiner
        # ("on the fifteenth" -> "fifteenth"); digit ordinals keep the
        # determiner because internal targets are copied verbatim.
        bare = re.fullmatch(r"the\s+(%s)" % _ORD_WORD_RX, d, re.I)
        return bare.group(1) if bare else d
    # MASSIVE shapes the genfix span list does not cover: cardinal month-day
    # ("feb four"), relative words, a bare ordinal after on/by and a month.
    for rx in (_MONTH_DAY, _DAY_MONTH):
        m = rx.search(text)
        if m:
            span = m.group(0).strip()
            if re.search(r"\bevery\s+$", text[:m.start()], re.I):
                span = "every " + span
            return span
    m = _REL_DATE.search(text)
    if m:
        return m.group(0).strip()
    m = _BARE_ORD.search(text)
    if m:
        return m.group(1).strip()
    # A misspelled ordinal after on/the/by is still a date token: return it as
    # written so the copied span keeps the request spelling.
    words = re.findall(r"[A-Za-z]+", text)
    for k, tok in enumerate(words):
        if tok.lower() not in CARDINALS and difflib.get_close_matches(
                tok.lower(), ORDINALS, n=1, cutoff=0.8):
            before = words[:k]
            if before and before[-1].lower() in ("on", "the", "by"):
                return tok
    m = _MONTH_ONLY.search(text)
    if m and m.group(0).lower() != "may":
        return m.group(0)
    for tok in re.findall(r"[A-Za-z]+", text):
        hit = difflib.get_close_matches(tok.lower(), WEEK, n=1, cutoff=0.7)
        if hit and tok[:1].lower() == hit[0][:1]:
            return hit[0].capitalize() if tok[0].isupper() else hit[0]
    return None


def clean_time(t):
    t = t.strip().lower().replace(" ", "")
    t = re.sub(r":{2,}", ":", t)  # 5::45pm -> 5:45pm
    if t in ("noon", "midnight"):
        return t
    hit = difflib.get_close_matches(t, ["noon", "midnight"], n=1, cutoff=0.75)
    if hit:
        return hit[0]
    m = re.match(r"^(\d{1,4})(?::(\d{2}))?(am|pm|ppm)?$", t)
    if not m:
        return t
    h, mi, ap = m.group(1), m.group(2), m.group(3)
    if ap == "ppm":
        ap = "pm"
    if mi is None:
        if len(h) == 3 and h[0] == h[1] == h[2]:
            h = h[:2]  # 111am -> 11am, not 1:11am
        elif len(h) == 3:
            h, mi = h[:1], h[1:]
        elif len(h) == 4:
            h, mi = h[:2], h[2:]
    return "%d%s%s" % (int(h), ":" + mi if mi else "", ap or "")


def _whole_tokens(pattern, low):
    """Regex matches that are not a fragment of a longer digit/colon run."""
    out = []
    for m in re.finditer(pattern, low):
        s, e = m.span()
        if s and (low[s - 1].isdigit() or low[s - 1] == ":"):
            continue
        if e < len(low) and low[e] == ":":
            continue
        out.append(m.group(0))
    return out


def req_time(text):
    """Complete time span from the request, verbatim.

    All general clock shapes are collected (hh:mm, h am/pm, o'clock,
    quarter/half past/to, spoken hour + day-part, midday/noon/lunchtime,
    modifier + hour, "-ish"/"sharp", early/late) and the most explicit one is
    returned whole, so "quarter past nine" is never reduced to "nine" and
    "9 in the morning" keeps its day-part.
    """
    if re.search(r"\b\d{1,2}:\d{2}:\d{2}", text):
        return None
    # Malformed but recoverable clock forms keep the historical normalisation
    # (5::45pm -> 5:45pm); target templates use the normalised value.
    if re.search(r"\b\d{1,2}::\d{2}", text):
        return _best_span(re.sub(r":{2,}", ":", text), _TIME_PATTERNS)
    low = text.lower()
    m = re.search(r"\btwelve\s+noon\b", text, re.I)
    if m:
        return m.group(0)
    # Durations keep their leading in/after/before when the request has it.
    m = re.search(
        r"\b((?:in|after|before|for)\s+)?((?:an?|one|two|three|four|five|six|"
        r"seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|\d+)\s+"
        r"(?:minutes?|hours?|days?|weeks?))(\s+(?:before|early|from\s+now))?",
        low)
    if m:
        return (m.group(1) or "") + m.group(2) + (m.group(3) or "")
    m = re.search(r"\bbefore\s+(\d{1,2}(?::\d{2})?\s*"
                  r"(?:a\.?\s?m\.?|p\.?\s?m\.?))", text, re.I)
    if m:
        return "before " + m.group(1)
    t = _best_span(text, _TIME_PATTERNS)
    if t:
        m = re.match(r"^(?:at|around|by)\s+(%s)$" % _NUM, t)
        if m:
            t = m.group(1)
        return t
    for tok in re.findall(r"[A-Za-z]+", text):
        # Short words such as "non" are prefixes of "noon", not typos of it.
        if len(tok) < 4:
            continue
        hit = difflib.get_close_matches(tok.lower(), ["noon", "midnight"], n=1,
                                       cutoff=0.75)
        if hit:
            return hit[0]
    m = re.search(r"\b(morning|afternoon|evening|night|lunchtime|weekend)\b",
                  low)
    if m:
        return m.group(1)
    return None


def _target_day(d):
    """MASSIVE date slots exclude next/this modifiers; req_day keeps them.

    req_day is a general-English API and preserves the request's modifier
    ("next Tuesday"), while the calendar target template follows the dataset
    convention of a bare weekday ("tuesday").
    """
    return re.sub(r"^(?:next|this|coming|upcoming)\s+", "", d, flags=re.I)


def rule_complete(r, line):
    """Append the missing fixed suffix of the family template."""
    fam = r["family"]
    if fam in LIST:
        m = re.match(r"^add (.+?)$", line)
        if m and " to my " not in m.group(1):
            return "add %s to my %s list" % (m.group(1), LIST[fam])
    if fam == "cmdcopy-meet" and line.startswith("schedule a meeting with ") \
            and " at " not in line:
        d, t = req_day(r["text"]), req_time(r["text"])
        base = re.sub(r" (on|for) .*$", "", line)
        if d and t:
            return "%s on %s at %s" % (base, _target_day(d), t)
    return line


def rule_fact_comma(r, line):
    if r["family"] == "cmdcopy-fact" and ", " in line:
        return line.split(", ", 1)[0]
    return line


def rule_fact_um(r, line):
    if r["family"] == "cmdcopy-fact" and line.endswith(" um"):
        return line[:-3]
    return line


def rule_listname(r, line):
    fam = r["family"]
    if fam in LIST:
        m = re.match(r"^(add .+ to my )(reading|shopping)( list)$", line)
        if m and m.group(2) != LIST[fam]:
            return m.group(1) + LIST[fam] + m.group(3)
    return line


def rule_meet_date(r, line):
    if r["family"] != "cmdcopy-meet":
        return line
    d = req_day(r["text"])
    if not d:
        return line
    d = _target_day(d)
    m = re.search(r" (on|for) (.+?) at ", line)
    if m:
        return line[:m.start()] + " on %s at " % d + line[m.end():]
    return line


def rule_meet_for(r, line):
    """Canonicalise "with X for <date>" to "with X on <date>"."""
    if r["family"] != "cmdcopy-meet":
        return line
    m = re.match(r"^(schedule a meeting with .+?) for (.+)$", line)
    if m and re.match(r"(?:\d{1,2}/\d{1,2}/\d{2,4}|%s)\b" % _DAYS,
                      m.group(2), re.I):
        return "%s on %s" % (m.group(1), m.group(2))
    return line


def rule_meet_time(r, line):
    if r["family"] != "cmdcopy-meet":
        return line
    t = req_time(r["text"])
    if not t:
        return line
    m = re.search(r" at (.+)$", line)
    if m:
        return line[:m.start()] + " at " + t
    return line


RULES = [rule_complete, rule_fact_comma, rule_fact_um, rule_listname,
         rule_meet_date, rule_meet_for, rule_meet_time]


def apply_rules(r):
    line = first_line(r["out"])
    for fn in RULES:
        line = fn(r, line)
    return line
