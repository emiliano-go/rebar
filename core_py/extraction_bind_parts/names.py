"""Capitalized name runs and title spans."""
import re

from core_py.shared import NUM_WORDS
from core_py.shared_words import DATE_WORDS
_unit_family = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'unit_family')
from core_py.extraction_bind_parts.common import _clean
from core_py.extraction_bind_parts.lexicons import (MEDIA_HEADS, VENUE_HEADS,
                                                    WEATHER_WORDS, _MONTH_RE,
                                                    _MONTHS, _TITLE_LEAD,
                                                    _WD_RE)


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
