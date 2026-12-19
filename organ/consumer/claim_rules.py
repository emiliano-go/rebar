"""General claim extraction from one turn: rules plus lightweight OpenIE.

One pass over a turn answers four questions:

* *when* - an absolute date, a relative offset resolved against the session
  date, a span, or a recurrence. The session date is the clock: a turn has no
  other one.
* *how much* - money, durations, counts, percentages, each with a dimension
  so a total never adds minutes to dollars.
* *what happened / what is true* - a first-person event (the verb and its
  object), a copular attribute (``my X is Y``), a state predicate (live in,
  work at, allergic to), and - through OpenIE - any declarative clause
  (subject, main verb, object) so an ordinary sentence is not lost just
  because nobody wrote a pattern for its verb.
* *what is preferred* - like / dislike / favorite / rather, with the context
  phrase the preference was stated in.

The output is the ``Claim`` record from :mod:`claims`: flat, JSON-serialisable,
and carrying its provenance (sentence, character span, extractor, rule id,
modality) so an error can be attributed to one pattern and a correction can
be ordered against what it replaces.

Design rules kept from the rules-only pass:

* Nothing here knows a benchmark, an answer, or a question id. The rules are
  closed-class English plus shapes (a number, a unit, a date), so a new
  domain reuses them unchanged.
* A question is not a fact: interrogative sentences are skipped entirely.
* A hypothetical is kept but marked and down-weighted; a plan is kept and
  marked ``planned``. Dropping them loses memories ("I'm planning to move"),
  keeping them unmarked asserts something the speaker did not.
* The extractor is allowed to be wrong, never unattributable: every claim
  names the sentence and span it came from.
"""
import re

try:
    from . import consumer_calendar as CAL
    from .claims import Claim, normalise_surface, singular
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from claims import Claim, normalise_surface, singular

try:
    from core_py import language_packs as LP
except ImportError:  # flat script path: make the repository root importable
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    from core_py import language_packs as LP

# ---------------------------------------------------------------- time

_RECUR_RE = re.compile(
    r"\b(?:every|each)\s+(day|week|month|year|morning|evening|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    r"|\b(\d+|one|two|three|four|five|six)\s+times?\s+(?:a|per|each)\s+"
    r"(day|week|month|year)\b"
    r"|\b(daily|weekly|monthly|yearly|annually)\b", re.I)


def _iso_day(date):
    """Calendar date tuple -> 'YYYY-MM-DD' (or '' when there is none)."""
    if not date:
        return ""
    try:
        return "%04d-%02d-%02d" % tuple(int(x) for x in date[:3])
    except (TypeError, ValueError):
        return ""


def resolve_time(sentence, base_iso):
    """(start, end, source) for a sentence: explicit date beats the session.

    A span ("from Monday to Wednesday") keeps both endpoints; an explicit
    date is the day the claim is about, not the day it was said. Recurrence
    wording stays in ``attrs`` because a repeated event is one rule, not N
    rows invented by the extractor.
    """
    base = CAL.parse_ref(base_iso) if base_iso else None
    if base:
        got = CAL.mentions(sentence, base)
        if got:
            m = got[0]
            end = _iso_day(m.get("hi")) if m.get("kind") == "range" else ""
            return _iso_day(m["date"]), end or None, "explicit"
    return base_iso, None, "session"


def recurrence(sentence):
    """The recurrence wording of a sentence, normalised, or None."""
    m = _RECUR_RE.search(sentence)
    if not m:
        return None
    if m.group(1):
        return "every %s" % m.group(1).lower()
    if m.group(2):
        n = _num(m.group(2))
        return "%s times per %s" % (n, m.group(3).lower())
    return {"daily": "every day", "weekly": "every week",
            "monthly": "every month", "yearly": "every year",
            "annually": "every year"}[m.group(4).lower()]


# ---------------------------------------------------------------- amounts

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
       "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
       "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
       "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
       "a": 1, "an": 1, "couple": 2, "dozen": 12}
_NUM_RE = (r"\d+(?:[.,]\d+)?|" + "|".join(sorted(_NUM, key=len, reverse=True)))

_DUR_UNITS = {
    "second": "seconds", "seconds": "seconds", "sec": "seconds",
    "minute": "minutes", "minutes": "minutes", "min": "minutes",
    "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours",
    "day": "days", "days": "days", "week": "weeks", "weeks": "weeks",
    "month": "months", "months": "months", "year": "years", "years": "years",
}
_MONEY_UNITS = {"$": "USD", "dollar": "USD", "dollars": "USD", "usd": "USD",
                "buck": "USD", "bucks": "USD", "euro": "EUR", "euros": "EUR",
                "eur": "EUR", "pound": "GBP", "pounds": "GBP", "gbp": "GBP"}


def _num(raw):
    raw = str(raw or "").strip().lower().replace(",", "")
    if raw in _NUM:
        return float(_NUM[raw])
    try:
        return float(raw)
    except ValueError:
        return None


_MONEY_RE = re.compile(
    r"(?:\$\s?(%s))|(?:(%s)\s*(dollars?|bucks?|usd|euros?|eur|pounds?|gbp))"
    % (_NUM_RE, _NUM_RE), re.I)
_DUR_RE = re.compile(r"\b(%s)[- ](second|minute|hour|day|week|month|year)s?\b"
                     % _NUM_RE, re.I)
_PCT_RE = re.compile(r"\b(%s)\s*(?:%%|percent)\b" % _NUM_RE, re.I)
_COUNT_RE = re.compile(r"\b(%s)\s+([a-z][a-z-]{2,})\b" % _NUM_RE, re.I)


def quantities(sentence):
    """Every amount in a sentence: {value, unit, dim, surface}."""
    out = []
    for m in _MONEY_RE.finditer(sentence):
        raw, unit = (m.group(1), "$") if m.group(1) else (m.group(2),
                                                         m.group(3))
        v = _num(raw)
        if v is not None:
            u = _MONEY_UNITS.get(unit.lower(), "USD")
            out.append({"value": v, "unit": u, "dim": "money",
                        "surface": m.group(0).strip()})
    for m in _DUR_RE.finditer(sentence):
        v = _num(m.group(1))
        if v is not None:
            u = _DUR_UNITS[m.group(2).lower()]
            out.append({"value": v, "unit": u, "dim": "duration",
                        "surface": m.group(0).strip()})
    for m in _PCT_RE.finditer(sentence):
        v = _num(m.group(1))
        if v is not None:
            out.append({"value": v, "unit": "percent", "dim": "percent",
                        "surface": m.group(0).strip()})
    for m in _COUNT_RE.finditer(sentence):
        v = _num(m.group(1))
        noun = m.group(2).lower()
        if v is None or noun in _DUR_UNITS or noun in ("times", "days", "weeks"):
            continue
        # "a lot", "a bit": an article plus a mass noun is not a count, and
        # storing it as quantity 1 turns a pleasantry into an expense.
        if m.group(1).lower() in ("a", "an") and not noun.endswith("s"):
            continue
        out.append({"value": v, "unit": singular(noun), "dim": "count",
                    "surface": m.group(0).strip()})
    # one amount per surface: money also matches the count rule ("3 dollars")
    seen, uniq = set(), []
    money_values = {q["value"] for q in out if q["dim"] == "money"}
    for q in out:
        if q["dim"] == "count" and q["value"] in money_values:
            continue
        key = (q["value"], q["dim"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(q)
    return uniq


# ---------------------------------------------------------------- pieces

# A sentence starts at an upper-case letter, a digit, a quote/bracket, or the
# opening marks Spanish and French prose put before the capital: "Hola.
# ¿Qué tal?" is two sentences, and the ASCII-only lookahead used to keep it one.
# Both classes are pack data, so a new language adds its own marks without an
# edit here.
_SPLIT_RE = re.compile(LP.sentence_split_pattern())
# Titles and common abbreviations whose period is not a sentence end, in every
# language the archive is read in. One union rather than a language switch: a
# wrong split turns a name into the next sentence, a wrong merge only keeps two
# sentences together, so the list stays conservative.
_ABBREV_RE = re.compile(LP.abbreviation_pattern(), re.I)


def sentences(text):
    out = []
    for line in str(text or "").split("\n"):
        line = line.strip(" -*\t")
        if not line:
            continue
        for s in _SPLIT_RE.split(line):
            s = s.strip()
            if len(s) >= 4:
                out.append(s)
    # "Dr. Felix" is one name: a split after a title would turn the value
    # into "Dr" and the name into the next sentence.
    merged = []
    for s in out:
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged


_NEG_RE = re.compile(r"\b(?:not|never|no longer|n't|didn't|don't|doesn't|"
                     r"wasn't|weren't|isn't|aren't|haven't|hasn't|hadn't|"
                     r"did not|do not|does not)\b", re.I)


def _negated(sentence):
    return bool(_NEG_RE.search(sentence))


_LEAD_TRIM = re.compile(
    r"^(?:to|a|an|the|my|your|our|his|her|their|some|any|another|this|that|"
    r"these|those|out|up|on|in|at|for|with|about|into|of|it|them|him|her|"
    r"back|over|around|through|down)\s+", re.I)
_TAIL_TRIM = re.compile(
    r"\s+(?:yesterday|today|tomorrow|last\s+\w+|this\s+\w+|next\s+\w+|"
    r"on\s+\w+|in\s+\w+|at\s+\w+|from\s+.*|because\b.*|so\b.*|but\b.*|"
    r"which\b.*|and\s+then\b.*)$", re.I)


def _phrase(text):
    """A noun phrase: leading function words and trailing clauses removed."""
    s = str(text or "").strip(" .,;:!?\"'()")
    prev = None
    while prev != s:
        prev = s
        s = _LEAD_TRIM.sub("", s)
    prev = None
    while prev != s:
        prev = s
        s = _TAIL_TRIM.sub("", s).strip(" .,;:!?\"'()")
    s = re.sub(r"\s+(?:now|currently|these days|at the moment)$", "", s,
               flags=re.I)
    return s


_HEAD_CUT = re.compile(
    r"\s+(?:on|in|at|from|for|with|about|of|and|but|because|when|while|"
    r"during|last|this|next|yesterday|today|tomorrow|after|before)\b.*$", re.I)


def _head(text):
    """The head noun phrase of an event object: "wedding of a friend on
    February 11" is the wedding, not the friend or the date."""
    return _HEAD_CUT.sub("", _phrase(text)).strip(" .,;:!?\"'()")


_EVENT_SKIP = {
    "think", "thought", "guess", "mean", "wonder", "know", "remember",
    "hope", "want", "wanted", "need", "needed", "would", "could", "should",
    "can", "will", "just", "also", "really", "actually", "recently",
    "finally", "then", "still", "already", "usually", "probably", "maybe",
    "have", "had", "has", "was", "were", "am", "is", "are", "be", "been",
    "being", "do", "did", "does", "don't", "didn't", "not", "never",
}

_FIRST_RE = re.compile(r"\bI(?:'ve|'m|'d|'ll|\s+have|\s+had|\s+was|\s+am)?"
                       r"\s+([a-z]+)\b", re.I)


def _event_parts(sentence):
    """(predicate, object phrase) of the first first-person clause."""
    m = _FIRST_RE.search(sentence)
    if not m:
        return None
    verb = m.group(1).lower()
    if verb in _EVENT_SKIP:
        # "I have a cat named X" is an attribute; "I was in Chicago" is an
        # event with a state verb. Keep only the latter as a weak event.
        return None
    tail = sentence[m.end():]
    obj = _head(tail)
    return singular(verb), obj or None


# ------------------------------------------------------------ v0 patterns

_ATTR_MY_RE = re.compile(
    r"\bmy ([a-z][a-z0-9 ']{2,40}?) (?:is|are|was|were|has been|had been|"
    r"changed to|became|now is|is now) ([^;!?]{1,80})", re.I)
_ATTR_STATE = [
    (re.compile(r"\bi (?:live|lived|moved|relocated) in ([^.;!?]{2,60})", re.I),
     "city"),
    (re.compile(r"\bi (?:work|worked) (?:at|for) ([^.;!?]{2,60})", re.I),
     "workplace"),
    (re.compile(r"\bi(?:'m| am) allergic to ([^.;!?]{2,60})", re.I),
     "allergy"),
    (re.compile(r"\bi(?:'m| am) (?:a|an) ([a-z][a-z ]{2,50})", re.I),
     "profession"),
    (re.compile(r"\bi(?:'ve| have) (?:a|an|one) ([a-z][a-z ]{2,30}?) "
                r"named ([A-Za-z][^.;!?]{1,30})", re.I), "named"),
    (re.compile(r"\bi (?:got|bought|adopted) (?:a|an|the) "
                r"([a-z][a-z ]{2,30}?) named ([A-Za-z][^.;!?]{1,30})", re.I),
     "named"),
]
_CORRECTION_RE = re.compile(r"\b(?:actually|correction|i meant|no wait|"
                            r"scratch that|update[: ])\b", re.I)


def _attribute_claims(sentence):
    out = []
    for m in _ATTR_MY_RE.finditer(sentence):
        key = normalise_surface(m.group(1))
        value = _phrase(m.group(2).strip(" ."))
        if key and value:
            out.append((key, value))
    for rx, kind in _ATTR_STATE:
        m = rx.search(sentence)
        if not m:
            continue
        if kind == "named":
            thing, name = _phrase(m.group(1)), _phrase(m.group(2))
            if thing and name:
                out.append((normalise_surface(thing), name))
        elif kind == "allergy":
            out.append(("allergy", _phrase(m.group(1))))
        else:
            out.append((kind, _phrase(m.group(1))))
    return [(k, v) for k, v in out if k and v and len(v) > 1]


_PREF_RULES = [
    (re.compile(r"\bi (?:really |absolutely )?(?:like|love|enjoy|adore|"
                r"prefer) ([^.;!?]{2,80})", re.I), 1, None),
    (re.compile(r"\bi (?:don't|do not|dont) (?:really )?(?:like|enjoy|"
                r"love|prefer) ([^.;!?]{2,80})", re.I), -1, None),
    (re.compile(r"\bi (?:hate|dislike|avoid|can't stand|cannot stand|"
                r"am tired of) ([^.;!?]{2,80})", re.I), -1, None),
    (re.compile(r"\bi(?:'m| am) (?:not )?(?:really |also |so |very )*"
                r"(?:a fan of|into|allergic to) "
                r"([^.;!?]{2,80})", re.I), 1, None),
    (re.compile(r"\bi(?:'d| would) rather ([^.;!?]{2,80})", re.I), 1, None),
    (re.compile(r"\bmy favorite ([a-z ]{2,30}) (?:is|are) ([^;!?]{2,60})",
                re.I), 1, "favorite"),
    (re.compile(r"\bi (?:usually|always|tend to) ([^.;!?]{2,80})", re.I), 1,
     "habit"),
    (re.compile(r"\b(?:hard rule|rule|constraint)\b[^.;!?]*?\bno "
                r"([^.;!?]{2,60})", re.I), -1, None),
]
_CTX_RE = re.compile(r"\b(?:for|when|while|during|at|in|on)\s+"
                     r"([a-z][a-z ]{2,30})$", re.I)


def _preference_claims(sentence):
    out = []
    lead = re.match(r"^(?:for|when it comes to|regarding|with)\s+"
                    r"([a-z][a-z ]{1,30}?)\s*[,:]", sentence, re.I)
    lead_ctx = _phrase(lead.group(1)) if lead else None
    for rx, pol, special in _PREF_RULES:
        m = rx.search(sentence)
        if not m:
            continue
        if special == "favorite":
            context, item = _phrase(m.group(1)), _phrase(m.group(2))
        else:
            item = _phrase(m.group(1))
            context = None
            cm = _CTX_RE.search(item)
            if cm:
                context = _phrase(cm.group(1))
                item = item[:cm.start()].strip(" ,")
            if context is None:
                context = lead_ctx
        if not item or len(item) < 2:
            continue
        if _negated(sentence) and pol > 0 and not special:
            pol = -1
        out.append((item, pol, context))
    return out


_LIST_CUE_RE = re.compile(
    r"\b(?:recommend|suggest|options?|choices?|alternatives?|favorites?|"
    r"read|watched|visited|tried|bought|liked|loved|include[sd]?|are|"
    r"were)[:\s]+(.{4,160})", re.I)
_ITEM_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|\bor\b)\s*", re.I)


def _list_claims(sentence):
    m = _LIST_CUE_RE.search(sentence)
    if not m:
        return []
    body = m.group(1)
    body = re.split(r"[.!?]", body)[0]
    parts = [_phrase(p) for p in _ITEM_SPLIT_RE.split(body)]
    parts = [p for p in parts if 2 <= len(p) <= 60]
    if len(parts) < 2:
        return []
    cue = sentence[m.start():m.end(1)].lower()
    collection = singular(re.split(r"\W+", cue.strip())[0])
    return [(collection, p) for p in parts]


# ------------------------------------------------------------------ openie
#
# The rule patterns above know a closed set of memories (my X is Y, I went to
# Z). Real conversations state most facts in ordinary declarative sentences -
# "The Plesiosaur had a blue scaly body", "6S is implemented in SIAC_GEE" -
# and those are exactly the turns an assistant-memory question is about. This
# section is the high-recall candidate generator for that shape:
#
#     subject  verb  object       ->  Claim(kind=event, predicate=verb)
#     subject  be    complement   ->  Claim(kind=attribute, key="is")
#     subject  be    participle P ->  Claim(kind=attribute, key=participle)
#     subject  have  object       ->  Claim(kind=attribute, key="has")
#
# It is deliberately permissive: a wrong candidate costs one filter decision
# later, a missed fact cannot be recovered. Every candidate records the
# sentence and the clause span it came from.

_WORD = re.compile(r"[A-Za-z0-9$][A-Za-z0-9_'&$%.-]*|\d+(?:[.,]\d+)?")
_DET = {"a", "an", "the", "this", "that", "these", "those", "my", "your",
        "his", "her", "their", "our", "its", "some", "any", "several",
        "many", "each", "every", "another"}

# frequent English verbs; the generator does not need to know them all, only
# enough that a main verb is found in a normal sentence
_VERBS = set("""
accept add admire adopt agree allow answer appear apply argue arrive ask
attend avoid bake be beat become begin believe belong bring build buy call
carry catch cause change check choose clean climb close come compare
complete consider contain continue cook cost cover create cut decide
deliver depend describe design develop die discover discuss do draw dream
drink drive drop eat enable end enjoy enter exist expect explain fall
face feel fill find finish fit fix fly follow forget forgive form gain get give
go grow guess happen hate have hear help hide hold hope hurt imagine
implement improve include increase indicate install intend introduce invite
join keep kill know last laugh lead learn leave lend let lie like list
live look lose love make manage marry mean meet mention mind miss move
need notice offer open order own paint pass pay pick place plan play
prefer prepare present produce provide publish pull push put raise reach
read receive recommend reduce refuse remember remove repeat replace
require reserve resist rest return ride ring rise run save say see seem
sell send serve set share shine show sing sit sleep smile solve sound
speak spend stand start stay stop study suggest supply support suppose
swear swim take talk teach tell tend thank think throw touch train
travel treat try turn understand use visit wait wake walk want warn wash
watch wear welcome win wish wonder work worry write
""".split())

_IRREG = {
    "had": "have", "went": "go", "got": "get", "made": "make", "took": "take",
    "said": "say", "saw": "see", "came": "come", "knew": "know",
    "thought": "think", "found": "find", "gave": "give", "told": "tell",
    "became": "become", "left": "leave", "felt": "feel", "brought": "bring",
    "began": "begin", "kept": "keep", "held": "hold", "wrote": "write",
    "stood": "stand", "heard": "hear", "meant": "mean", "met": "meet",
    "ran": "run", "paid": "pay", "sat": "sit", "spoke": "speak",
    "led": "lead", "grew": "grow", "lost": "lose", "fell": "fall",
    "sent": "send", "built": "build", "drew": "draw", "broke": "break",
    "spent": "spend", "rose": "rise", "drove": "drive", "bought": "buy",
    "wore": "wear", "chose": "choose", "ate": "eat", "flew": "fly",
    "sold": "sell", "shown": "show", "given": "give", "taken": "take",
    "written": "write", "done": "do", "seen": "see",
}
_AUX = {"is", "are", "was", "were", "am", "be", "been", "being", "will",
        "would", "can", "could", "should", "may", "might", "must", "shall",
        "do", "does", "did", "not", "n't", "to"}
_COPULA = {"is", "are", "was", "were", "am", "be", "been", "being"}
_HAVE = {"has", "have", "had"}
_ADV = {"also", "just", "still", "already", "really", "finally", "often",
        "usually", "always", "never", "sometimes", "probably", "maybe",
        "actually", "even", "only", "then", "now", "here", "there", "very",
        "quite", "rather", "almost", "nearly", "recently", "soon", "later"}
_PREPS = {"in", "at", "on", "for", "with", "by", "from", "to", "into",
          "about", "of", "as", "through", "during", "after", "before",
          "under", "over", "between", "against", "around", "without"}
_SKIP_SUBJECT = {"you", "we", "i", "there", "here", "this", "that", "these",
                 "those", "it", "they", "he", "she", "one", "what", "who"}
_CLAUSE_CUT = re.compile(
    r"\s+(?:because|which|that|who|whom|whose|when|while|if|unless|though|"
    r"although|so that|but|and then|where|whereas)\b", re.I)
_TAIL_CUT = re.compile(
    r"\s+(?:because|which|that|who|when|while|if|though|although|so)\b.*$",
    re.I)


def _tokens(text):
    return [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text)]


def _lemma(word):
    w = word.lower()
    if w in _IRREG:
        return _IRREG[w]
    if w in _VERBS:
        return w
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            base = w[:-len(suf)]
            if base in _VERBS:
                return base
            if suf == "ing":
                cand = base + "e"
                if cand in _VERBS:
                    return cand
    return w


def _verb_score(tokens, k):
    """How likely tokens[k] is the finite main verb of the clause."""
    w = tokens[k][0].lower()
    prev = tokens[k - 1][0].lower() if k else ""
    if w in _ADV or w in {"not", "n't", "to"}:
        return -1
    if w in _HAVE or w in _COPULA:
        score = 3
    elif w in _IRREG or w in _VERBS:
        score = 2
    elif prev in _AUX and w.endswith(("ed", "en")):
        score = 2
    else:
        return -1
    nxt = tokens[k + 1][0].lower() if k + 1 < len(tokens) else ""
    if nxt in _DET or nxt.isdigit() or nxt in {"$", "a", "an", "the", "my",
                                              "his", "her", "their", "our"}:
        score += 2
    elif nxt in _PREPS:
        score += 1
    return score


def _clean_openie(phrase, max_tokens=12):
    words = phrase.strip(" ,.;:!?").split()
    while words and words[0].lower() in _DET | _ADV:
        words = words[1:]
    while words and words[-1].lower() in {"and", "or", "but", "with", "in",
                                         "on", "at", "for", "to", "of"}:
        words = words[:-1]
    return " ".join(words[:max_tokens])


def _qty(text):
    m = re.search(r"(?:\$\s?(\d+(?:\.\d+)?))|(\d+(?:\.\d+)?)", text)
    if not m:
        return None, None
    v = float(m.group(1) or m.group(2))
    if m.group(1):
        return v, "USD"
    tail = text[m.end():m.end() + 12].split()
    unit = singular(tail[0]) if tail else None
    return v, unit


def clauses(text):
    """Candidate triples from one turn: dicts with subject/verb/object/span."""
    out = []
    for raw in re.split(r"(?<=[.!?])\s+|\n+", str(text or "")):
        s = raw.strip(" -*\t")
        if len(s) < 8 or s.endswith("?"):
            continue
        toks = _tokens(s)
        if len(toks) < 3:
            continue
        # first verb after at least one subject token
        scored = [(_verb_score(toks, k), k) for k in range(1, len(toks))]
        scored = [sk for sk in scored if sk[0] > 0]
        if not scored:
            continue
        best = max(s for s, _ in scored)
        vi = next(k for s, k in scored if s == best)
        subj = " ".join(t[0] for t in toks[:vi]).strip()
        verb = toks[vi][0].lower()
        rest = s[toks[vi][2]:].strip()
        rest = _CLAUSE_CUT.sub("", rest).strip()
        rest = _TAIL_CUT.sub("", rest).strip()
        if not subj or not rest:
            continue
        # skip imperatives and generic second-person advice
        if subj.lower().split()[0] in _SKIP_SUBJECT:
            continue
        # multiword subject: keep it, but drop a leading conjunction
        subj = re.sub(r"^(?:and|but|so|also)\s+", "", subj, flags=re.I)
        if not subj:
            continue
        obj = _clean_openie(rest)
        if not obj:
            continue
        out.append({"subject": _clean_openie(subj, 8), "verb": verb,
                    "lemma": _lemma(verb), "object": obj, "raw": rest,
                    "sentence": s})
    return out


def _openie_claims(text, *, session_id, session_date, turn=0, speaker="user"):
    """OpenIE candidates as Claim records with clause provenance."""
    out = []
    for cl in clauses(text):
        subj, verb, obj = cl["subject"], cl["verb"], cl["object"]
        qty, unit = _qty(obj)
        common = dict(session_id=session_id, session_date=session_date,
                      turn=turn, speaker=speaker, text=cl["sentence"],
                      sentence=cl["sentence"], extractor="openie",
                      confidence=0.35, time_start=session_date)
        if verb in _COPULA:
            participle = obj.split()[0].lower() if obj else ""
            m = re.match(r"^(\w+)\s+(?:in|at|on|by|with|for|from|to)\s+(.+)$",
                         obj, re.I)
            if participle.endswith(("ed", "en")) and m:
                out.append(Claim(kind="attribute", entity=subj,
                                 predicate=_lemma(m.group(1)),
                                 value=_clean_openie(m.group(2)),
                                 rule_id="openie.passive", **common))
            else:
                out.append(Claim(kind="attribute", entity=subj,
                                 predicate="is", value=obj,
                                 rule_id="openie.copula", **common))
        elif verb in _HAVE:
            out.append(Claim(kind="attribute", entity=subj, predicate="has",
                             value=obj, quantity=qty, unit=unit,
                             rule_id="openie.have", **common))
        else:
            out.append(Claim(kind="event", entity=obj, predicate=cl["lemma"],
                             value=obj, quantity=qty, unit=unit,
                             rule_id="openie.svo", **common))
    return out


# --------------------------------------------------------------- v0 claims

def _v0_claims(text, *, session_id, session_date, turn=0, speaker="user"):
    """The rules-only pass: first-person events, attributes, prefs, lists."""
    claims = []
    for sentence in sentences(text):
        start, end, tsrc = resolve_time(sentence, session_date)
        rec = recurrence(sentence)
        qs = quantities(sentence)
        base = dict(session_id=session_id, session_date=session_date,
                    turn=turn, speaker=speaker, text=sentence,
                    time_start=start, time_end=end, time_source=tsrc)
        correction = bool(_CORRECTION_RE.search(sentence))
        made = False
        for key, value in _attribute_claims(sentence):
            claims.append(Claim(kind="attribute", entity=key, predicate=key,
                                value=value, confidence=0.7 if correction
                                else 0.55,
                                attrs={"correction": correction}, **base))
            made = True
        for item, pol, context in _preference_claims(sentence):
            claims.append(Claim(kind="preference", entity=item,
                                predicate="preference", value=item,
                                polarity=pol, context=context,
                                confidence=0.7, **base))
            made = True
        for collection, item in _list_claims(sentence):
            claims.append(Claim(kind="list_item", entity=item,
                                predicate="list", value=item,
                                collection=collection, confidence=0.6,
                                **base))
            made = True
        parts = _event_parts(sentence)
        if parts:
            pred, obj = parts
            # One amount per event: "spent $120 on repairs and $80 on parts"
            # is two expenses, and collapsing it to the first amount makes a
            # sum question wrong by exactly the second one.
            pieces = []
            for q in qs:
                tail = sentence.split(q["surface"], 1)[-1]
                tail = re.split(r"\band\b|,", tail)[0]
                tail = re.sub(r"^\s*(?:on|for|in|at|to|of)\s+", "", tail,
                              flags=re.I)
                local = _head(tail)
                pieces.append((q, local or obj))
            if not pieces:
                pieces = [(None, obj)]
            for q, entity in pieces:
                claims.append(Claim(
                    kind="event", entity=entity or pred, predicate=pred,
                    value=entity, polarity=-1 if _negated(sentence) else 1,
                    quantity=q["value"] if q else None,
                    unit=q["unit"] if q else None,
                    confidence=0.6,
                    attrs={"recurrence": rec} if rec else {},
                    **base))
            made = True
        if not made and qs:
            q = qs[0]
            # An amount with no first-person verb is still an assertion -
            # "the lenses bill was $80" - and a sum cannot see it if it is
            # filed as a bare number. Give it an expense event with the
            # nearest noun phrase as its object, so the receipt merges with
            # the original charge instead of vanishing.
            if q["dim"] in ("money", "duration"):
                pos = sentence.find(q["surface"])
                before = sentence[:pos] if pos > 0 else ""
                m = re.search(r"(?:on|for|at)\s+([^,.;]{2,60})$", before, re.I)
                obj = _head(m.group(1)) if m else _head(
                    re.sub(r"^.*?\b(?:the|my|a|an|our)\b", "", before))
                claims.append(Claim(
                    kind="event", entity=obj or None,
                    predicate="expense" if q["dim"] == "money" else "lasted",
                    value=obj or None, quantity=q["value"], unit=q["unit"],
                    confidence=0.45, **base))
            else:
                claims.append(Claim(kind="quantity", entity=None,
                                    predicate="quantity",
                                    quantity=q["value"], unit=q["unit"],
                                    confidence=0.4, **base))
        if made and qs and not parts:
            # a preference or attribute carrying a number ("my budget is
            # $500") keeps the amount on the claim that owns the sentence
            last = claims[-1]
            if last.quantity is None:
                last.quantity, last.unit = qs[0]["value"], qs[0]["unit"]
    return claims


# --------------------------------------------------------------- v1 claims
#
# v0 reads only first-person clauses and a short copular list. Real memory
# conversations (and the synthetic gold set) also assert facts about named
# people, restate them through pronouns, correct themselves, plan rather than
# report, and hand the assistant a recommendation to remember. v1 keeps the
# v0 claim as the base and adds:
#
# * third-person and possessive subjects ("my sister is Anna", "Anna works
#   at ...");
# * more state predicates (lives/works/from/owns/drives/married/diet/status);
# * corrections and updates ("actually", "changed to", "now");
# * modality - a plan is kept but marked planned, a hypothetical is marked
#   and down-weighted, a question is not a fact at all;
# * provenance - sentence, char span, rule id and extractor on every claim.

_PLANNED_RE = re.compile(
    r"\b(?:planning to|plan to|going to|gonna|will\b|want to|hope to|"
    r"intend to|thinking about|next (?:week|month|year|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|sunday)|tomorrow|soon)\b", re.I)
_HYPO_RE = re.compile(
    r"\b(?:if\b|would\b|could\b|might\b|maybe\b|perhaps\b|what if|"
    r"wish\b|dream(?:ed|ing)? of|suppose|imagine)\b", re.I)
_QUESTION_START = re.compile(
    r"^(?:what|how|when|where|who|why|which|do|does|did|can|could|should|"
    r"would|is|are|was|were|have|has|will|may|might)\b", re.I)


def modality_of(sentence):
    low = sentence.lower()
    if _HYPO_RE.search(low):
        return "hypothetical"
    if _PLANNED_RE.search(low):
        return "planned"
    return "asserted"


def is_question(sentence):
    return sentence.rstrip().endswith("?") or bool(
        _QUESTION_START.match(sentence.strip()))


_REL_RE = (r"(?:sister|brother|partner|wife|husband|mom|mother|dad|father|"
           r"daughter|son|cousin|friend|boss|manager|dentist|doctor|"
           r"neighbour|neighbor|roommate|landlord|therapist|trainer)")


def _clean_value(text):
    return _phrase(str(text or "").strip(" ."))


_ATTR_EXTRA = [
    (r"\bi (?:live|lived|moved|relocated) (?:to|in) ([^.;!?]{2,60})",
     "city", "state.city"),
    (r"\bi (?:work|worked) (?:at|for) ([^.;!?]{2,60})",
     "workplace", "state.work"),
    (r"\bi(?:'m| am) (?:from|originally from) ([^.;!?]{2,50})",
     "origin", "state.origin"),
    (r"\bi(?:'m| am) (?:married|engaged) to ([^.;!?]{2,40})",
     "partner", "state.partner"),
    (r"\bi(?:'m| am) (?:vegan|vegetarian|pescatarian|gluten[- ]free)",
     "diet", "state.diet"),
    (r"\bi(?:'m| am) (?:single|divorced|widowed|married)",
     "status", "state.status"),
    (r"\bi (?:drive|own) (?:a|an|the) ([^.;!?]{2,50})",
     "vehicle", "state.vehicle"),
    (r"\bi(?:'ve| have) (?:a|an|one) ([a-z][a-z ]{2,30}?) named "
     r"([A-Za-z][^.;!?]{1,30})", "named", "state.named"),
    (r"\bmy ([a-z][a-z ']{2,30}?) (?:changed|moved|switched) to "
     r"([^.;!?]{1,60})", "attr", "attr.update"),
    (r"\b([A-Z][a-z]+) is my (%s)\b" % _REL_RE, "relation", "attr.relation"),
    (r"\bmy (%s),? ([A-Z][a-z]+)\b" % _REL_RE, "relation", "attr.relation"),
    (r"\b([A-Z][a-z]+) (?:works|worked) (?:at|for) ([^.;!?]{2,50})",
     "person_work", "attr.person_work"),
    (r"\b([A-Z][a-z]+) (?:lives|lived) in ([^.;!?]{2,50})",
     "person_city", "attr.person_city"),
]

_PREF_EXTRA = [
    (re.compile(r"\bi(?:'m| am) (?:really )?into ([^.;!?]{2,80})", re.I), 1),
    (re.compile(r"\bi(?:'d| would) rather ([^.;!?]{2,80})", re.I), 1),
    (re.compile(r"\bi (?:never|always|usually) ([^.;!?]{2,80})", re.I), 1),
    (re.compile(r"\bi(?:'m| am) not (?:really )?(?:a fan of|into) "
                r"([^.;!?]{2,80})", re.I), -1),
    (re.compile(r"\b([^.;!?]{2,60}) is my favorite ([a-z ]{2,30})", re.I), 1),
]


def _extra_claims(sentence):
    """Extra (kind, entity, predicate, value, polarity, rule) tuples."""
    out = []
    for rx, key, rule in _ATTR_EXTRA:
        m = re.search(rx, sentence)
        if not m:
            continue
        groups = [g for g in m.groups() if g]
        if not groups:
            continue
        if key == "relation":
            person, rel = _clean_value(m.group(1)), _clean_value(m.group(2))
            out.append(("attribute", rel, "name", person, 1, rule))
        elif key == "person_work":
            person, company = _clean_value(m.group(1)), _clean_value(m.group(2))
            out.append(("attribute", person, "workplace", company, 1, rule))
        elif key == "person_city":
            person, city = _clean_value(m.group(1)), _clean_value(m.group(2))
            out.append(("attribute", person, "city", city, 1, rule))
        elif key == "named":
            thing, name = _clean_value(m.group(1)), _clean_value(m.group(2))
            out.append(("attribute", thing, "name", name, 1, rule))
        else:
            out.append(("attribute", key, key, _clean_value(groups[0]), 1,
                        rule))
    for rx, pol in _PREF_EXTRA:
        m = rx.search(sentence)
        if not m:
            continue
        if "favorite" in rx.pattern:
            item, context = _clean_value(m.group(1)), _clean_value(m.group(2))
        else:
            item, context = _clean_value(m.group(1)), None
        if item and len(item) > 1:
            out.append(("preference", item, "preference", item, pol,
                        "pref.extra"))
    return out


def _annotate(claim, text, sentence, offset):
    claim.sentence = sentence
    pos = text.find(sentence, offset)
    claim.span_start = pos if pos >= 0 else None
    if claim.span_end is None and claim.span_start is not None:
        claim.span_end = claim.span_start + len(sentence)
    claim.extractor = "rules"
    claim.modality = modality_of(sentence)
    if claim.modality != "asserted":
        claim.confidence = min(claim.confidence, 0.2)
    if _CORRECTION_RE.search(sentence):
        claim.attrs["correction"] = True
        claim.confidence = max(claim.confidence, 0.6)
    if _negated(sentence):
        claim.attrs["negated_sentence"] = True
    return claim


def _merge(claims):
    """One claim per (kind, entity, value, day); keep the best confidence."""
    out, index = [], {}
    for c in claims:
        key = (c.kind, normalise_surface(c.entity),
               normalise_surface(c.value), c.time_start, c.polarity)
        if key in index:
            old = index[key]
            if c.confidence > old.confidence:
                for k, v in c.attrs.items():
                    old.attrs.setdefault(k, v)
                old.confidence = c.confidence
            continue
        index[key] = c
        out.append(c)
    return out


def _near_dupe(claim, claims):
    """Drop an OpenIE candidate a typed rule already stated better."""
    if claim.rule_id is None or not claim.rule_id.startswith("openie"):
        return False
    val = normalise_surface(claim.value or claim.entity)
    if not val:
        return True
    for other in claims:
        if other is claim:
            continue
        if other.rule_id and other.rule_id.startswith("openie"):
            continue
        oval = normalise_surface(other.value or other.entity)
        if not oval:
            continue
        if val in oval or oval in val:
            return True
    return False


_LIST_BAD_START = re.compile(
    r"^(?:you|i|we|they|it|he|she|can|could|should|would|will|are|is|was|"
    r"were|have|has|had|but|and|or|so|because|if|when|while|that|which|"
    r"there|this|these|those|not|also|just|really|very|maybe|perhaps)\b",
    re.I)


def _list_item_ok(item, collection):
    """A list item is a short noun phrase, not the rest of a clause."""
    if not item or len(item) < 2 or len(item) > 60:
        return False
    toks = item.split()
    if len(toks) > 7:
        return False
    if _LIST_BAD_START.match(item):
        return False
    if "?" in item or item.endswith(":") or ":" in item:
        return False
    if collection in ("are", "were", "is", "was"):
        return False
    return True


_ADVERBS = {"finally", "just", "also", "still", "already", "recently",
            "never", "always", "usually", "actually", "really", "even",
            "probably", "maybe", "then", "now", "once", "again"}


def _drop_or_fix(claims, speaker):
    """Speaker policy plus the two noisy shapes v0 over-produces."""
    out = []
    for c in claims:
        if c.kind == "list_item":
            coll = normalise_surface(c.collection)
            if not _list_item_ok(c.value or c.entity or "", coll):
                continue
        if speaker == "assistant":
            # the assistant's "I ..." is the assistant talking about itself,
            # not a fact about the user. Keep it for recall (it often
            # restates the user's fact) but at low confidence, and never let
            # it outrank the user's own turn.
            c.confidence = min(c.confidence, 0.25)
            c.attrs["speaker_source"] = "assistant"
        if c.kind == "event" and c.predicate in _ADVERBS:
            continue
        out.append(c)
    return out


def extract_claims(text, *, session_id, session_date, turn=0, speaker="user"):
    """All claims in one turn, with provenance and modality."""
    base = _v0_claims(text, session_id=session_id, session_date=session_date,
                      turn=turn, speaker=speaker)
    base.extend(_openie_claims(text, session_id=session_id,
                               session_date=session_date, turn=turn,
                               speaker=speaker))
    offset = 0
    for sentence in sentences(text):
        start, end, tsrc = resolve_time(sentence, session_date)
        rec = recurrence(sentence)
        common = dict(session_id=session_id, session_date=session_date,
                      turn=turn, speaker=speaker, text=sentence,
                      time_start=start, time_end=end, time_source=tsrc)
        if is_question(sentence):
            offset += len(sentence) + 1
            continue
        for kind, entity, pred, value, pol, rule in _extra_claims(sentence):
            if not entity or not value:
                continue
            base.append(Claim(
                kind=kind, entity=entity, predicate=pred, value=value,
                polarity=pol, confidence=0.5,
                attrs={"recurrence": rec} if rec else {}, rule_id=rule,
                **common))
        offset += len(sentence) + 1
    offset = 0
    for sentence in sentences(text):
        for c in base:
            if c.sentence is None and c.text == sentence:
                _annotate(c, text, sentence, offset)
        offset += len(sentence) + 1
    for c in base:
        if c.sentence is None:
            c.sentence = c.text
            c.extractor = "rules"
        # Modality is a property of the sentence, not of the pattern that
        # read it: an OpenIE triple from "if I had a boat" is as hypothetical
        # as a rule's, and must be marked and down-weighted the same way.
        c.modality = modality_of(c.sentence or c.text)
        if c.modality != "asserted":
            c.confidence = min(c.confidence, 0.2)
        if c.time_start == c.session_date and c.sentence:
            start, end, tsrc = resolve_time(c.sentence, session_date)
            if tsrc == "explicit":
                c.time_start, c.time_end = start, end
                c.time_source = tsrc
    kept = [c for c in base if not _near_dupe(c, base)]
    return _merge(_drop_or_fix(kept, speaker))
