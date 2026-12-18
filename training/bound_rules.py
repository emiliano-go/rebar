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


def family_of(text):
    """Request-only family cue classifier (mirrors combine_eval.family_of).

    Deterministic, no row metadata, so callers without a gold family can fill
    r["family"] before apply_rules().
    """
    low = text.lower()
    if re.search(r"\b(remember|forget|note that|note tat|nte that)\b", low) \
            or re.search(r"\bmy\b.+\bis\b", low):
        return "cmdcopy-fact"
    if re.search(r"\bm+e{2,}t?ing\b|\bcalendar\b", low) \
            or (re.search(_DAYS, low) and re.search(_TIME, low)) \
            or re.search(r"\bsee\b.+\bon\b", low):
        return "cmdcopy-meet"
    if re.search(r"\br(?:ead|aed|eda|eed)\w*\b|\bbook\b", low):
        return "cmdcopy-read"
    if re.search(r"\bshopping\b|\bgrocer|\bstore\b|\bout of\b|\blist\b", low):
        return "cmdcopy-shop"
    if re.search(r"\bput\b|\bneed\b|\badd\b", low):
        return "cmdcopy-shop"
    return "cmdcopy-read"


def req_day(text):
    """Date slot from the request: weekday/relative word (request case kept),
    numeric dd/mm/yy, or a fuzzy weekday match for typos like friiday."""
    low = text.lower()
    for w in WEEK + ["tomorrow", "today"]:
        m = re.search(r"\b%s\b" % w, text, re.I)
        if m:
            return m.group(0)
    m = re.search(r"\b(\d{1,2}/\d{1,2}/\d{2})\b", low)
    if m:
        return m.group(1)
    for tok in re.findall(r"[A-Za-z]+", low):
        hit = difflib.get_close_matches(tok, WEEK, n=1, cutoff=0.7)
        if hit:
            return hit[0]
    return None


def clean_time(t):
    t = t.strip().lower().replace(" ", "")
    t = re.sub(r":{2,}", ":", t)  # 5::45pm -> 5:45pm
    if t in ("noon", "midnight"):
        return t
    m = re.match(r"^(\d{1,4})(?::(\d{2}))?(am|pm|ppm)?$", t)
    if not m:
        return t
    h, mi, ap = m.group(1), m.group(2), m.group(3)
    if ap == "ppm":
        ap = "pm"
    if mi is None:
        if len(h) == 3:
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

    Malformed forms are normalised (5::45pm -> 5:45pm) and fallback matches
    must be whole tokens, so a bad candidate can never degrade to a fragment
    such as 45pm.
    """
    low = re.sub(r":{2,}", ":", text.lower())
    m = re.search(r"(?:at|around)\s+([^\s,]+)", low)
    cand = [m.group(1)] if m else []
    cand += _whole_tokens(r"\b\d{1,2}:\d{2}(?:am|pm)?\b", low)
    cand += _whole_tokens(r"\b\d{1,2}(?:am|pm)\b", low)
    cand += re.findall(r"\b(noon|midnight)\b", low)
    for c in cand:
        c = clean_time(c)
        if re.match(r"^\d{1,2}(:\d{2})?(am|pm)?$", c) or c in ("noon",
                                                              "midnight"):
            return c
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
         rule_meet_date, rule_meet_time]


def apply_rules(r):
    line = first_line(r["out"])
    for fn in RULES:
        line = fn(r, line)
    return line
