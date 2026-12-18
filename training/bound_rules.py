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
_TIME = r"\b\d{1,2}(:\d{2})?\s*(am|pm)?\b|noon|midnight"

# General calendar cues.  Derived from the MASSIVE en-US *train* split only
# (810 calendar_set utterances against the other intents): remind/reminder,
# meeting, calendar, appointment, event and weekday/time words are the words
# that separate calendar requests from the rest.  No dev/test utterance is
# used, and the cues are ordinary English words, not dataset strings.
_CAL_NOUN = re.compile(
    r"\b(?:meeting|calendar|appointment|reminder|schedule|invitation)\b")
_CAL_WEAK = re.compile(r"\b(?:event|party|birthday|anniversary|reservation)\b")
_CAL_VERB = re.compile(
    r"\b(?:remind|set|create|make|add|put|mark|plan|book|arrange)\b")
_DAYWORD = re.compile(
    r"\b(?:(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?|"
    r"today|tomorrow|tonight|weekdays?|weekend|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\b")
_TIMEWORD = re.compile(
    r"\b(?:\d{1,2}(?::\d{2})?\s*(?:a\.?\s?m\.?|p\.?\s?m\.?)|noon|midnight)\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:thirty|fifteen|forty five))?\s*(?:a\.?\s?m\.?|p\.?\s?m\.?)\b")
_LIST_HINT = re.compile(
    r"\b(?:reading|shopping)\s+list\b|\bstore\b|\bgrocer\w*\b|\bout of\b|"
    r"\bread\b|\bbook\b")


def _calendar_cue(text, low):
    """True when the request has a general calendar/meeting cue."""
    if _CAL_NOUN.search(low) or re.search(r"\bremind\w*\b", low) \
            or re.search(r"\bm+e{2,}t?ing\b", low):
        return True
    day, tim = bool(_DAYWORD.search(low)), bool(_TIMEWORD.search(low))
    if day and tim:
        return True
    if _CAL_WEAK.search(low) and (day or tim):
        return True
    if day and _CAL_VERB.search(low):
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
    # request explicitly names a reading/shopping destination.
    if _calendar_cue(text, low) and not _LIST_HINT.search(low):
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
_ORD = (r"\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|"
        r"seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|"
        r"fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
        r"nineteenth|twentieth|thirtieth|twenty[- ]\w+|thirty[- ]\w+|"
        r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve")


def _month_day(text):
    """Month-day span verbatim: 'march fifth', 'may fifth', 'april two'."""
    pats = (r"\b(?:%s)\.?\s+(?:the\s+)?(?:%s)\b" % (_MONTH, _ORD),
            r"\b(?:the\s+)?(?:%s)\s+(?:of\s+)?(?:%s)\.?\b"
            % (_ORD, _MONTH))
    for pat in pats:
        m = re.search(pat, text, re.I)
        if m:
            return m.group(0)
    return None


def req_day(text):
    """Date slot from the request: weekday/relative word (request case kept),
    numeric dd/mm/yy, or a fuzzy weekday match for typos like friiday.

    An explicit numeric date always wins: in "meeting with Today for
    15/12/26 at 11am" the word Today is the person anchor, not the date.  When
    no numeric date is present, a weekday/relative word after an on/for
    marker is preferred over the same word inside the anchor slot.
    """
    low = text.lower()
    m = re.search(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b", low)
    if m:
        return m.group(1)
    seg = text
    mk = re.search(r"\b(?:on|for)\s+", low)
    if mk:
        seg = text[mk.end():]
    for src in (seg, text):
        m = re.search(r"\b(?:next|this|coming|upcoming)\s+(?:%s)\b"
                      % "|".join(WEEK), src, re.I)
        if m:
            return m.group(0)
    for src in (seg, text):
        m = re.search(r"\b(?:(?:%s)s?|tomorrow(?:'s|s)?|today)\b"
                      % "|".join(WEEK), src, re.I)
        if m:
            return m.group(0)
    for src in (seg, text):
        d = _month_day(src)
        if d:
            return d
        m = re.search(r"\bthe\s+%s\b" % _ORD, src, re.I)
        if m:
            return m.group(0)
    for tok in re.findall(r"[A-Za-z]+", text):
        hit = difflib.get_close_matches(tok.lower(), WEEK, n=1, cutoff=0.7)
        if hit:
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
    """Time slot from the request, preferring the expression after at/around.

    Well-formed clock expressions are returned as written (a space before
    am/pm is part of the span); malformed ones are normalised
    (5::45pm -> 5:45pm).  Spelled expressions keep the request's wording.
    """
    m = re.search(r"\btwelve\s+noon\b", text, re.I)
    if m:
        return m.group(0)
    low = re.sub(r":{2,}", ":", text.lower())
    cand = []
    m = re.search(r"(?:at|around)\s+([^\s,]+(?:\s*(?:am|pm|a\.m\.|p\.m\.))?)",
                  low)
    if m:
        cand.append(m.group(1))
    cand += _whole_tokens(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b", low)
    cand += _whole_tokens(r"\b\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.)\b", low)
    cand += re.findall(r"\b(noon|midnight)\b", low)
    for c in cand:
        c = re.sub(r"\s+", " ", c)
        if re.match(r"^\d{1,2}(:\d{2})?(\s?(am|pm))?$", c) \
                or c in ("noon", "midnight"):
            return c
        c = clean_time(c)
        if re.match(r"^\d{1,2}(:\d{2})?(am|pm)?$", c) or c in ("noon",
                                                              "midnight"):
            return c
    # half past four / quarter to five / seven o'clock
    m = re.search(
        r"\b(?:half\s+past|quarter\s+(?:past|to))\s+"
        r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve)\b", text, re.I)
    if m:
        return m.group(0)
    m = re.search(
        r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve)\s+o'?clock\b", text, re.I)
    if m:
        return m.group(0)
    # Spelled clock expressions ("two p. m.", "eight hundred am") are copied
    # verbatim: the target keeps the request's own wording.
    m = re.search(
        r"\b((?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve)(?:\s+hundred)?(?:\s+(?:thirty|fifteen|forty five))?\s*"
        r"(?:a\.?\s?m\.?|p\.?\s?m\.?))", text, re.I)
    if m:
        return m.group(1)
    # A spelled hour (optionally with minutes) is a time after at/around.
    m = re.search(r"\b(?:at|around)\s+((?:one|two|three|four|five|six|seven|"
                  r"eight|nine|ten|eleven|twelve)(?:\s+(?:thirty|fifteen|"
                  r"forty five))?)\b", text, re.I)
    if m:
        return m.group(1)
    return None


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
            return "%s on %s at %s" % (base, d, t)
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
