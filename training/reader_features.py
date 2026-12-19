"""Structured reader features: the Python half of `organ-rs/src/reader_features.rs`.

Six deterministic features over a (question, passage) pair, with the
metadata a conversational archive already knows (turn date, speaker):

    date      9  distance between the question's date and the passage's
    speaker   4  question's wanted speaker vs the turn's speaker
    qtype    16  question shape x whether the passage can support it
    unit      7  units asked for vs units present
    validity  6  current/past/update/conflict cues and recency
    coverage  6  share of the question's content words present

The Rust side is the serving authority; this side is what the trainer reads
and what the fixtures are generated from. Every bucket function below is a
line-for-line mirror of the Rust one, and `reader_feature_fixtures.json` is
read by both test suites: a change on one side alone fails the other.

Nothing here touches an archive, a model or LongMemEval. It is text in,
small integers out.
"""

import json
import os
import re

FEATURE_NAMES = ("date", "speaker", "qtype", "unit", "validity", "coverage")
FEATURE_BUCKETS = (9, 4, 16, 7, 6, 6)
FEATURE_TOTAL = sum(FEATURE_BUCKETS)
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "reader_feature_fixtures.json")

_WORD = re.compile(r"\w+", re.UNICODE)
_DATE = re.compile(r"(?<!\d)(\d{4})([-/])(\d{1,2})\2(\d{1,2})")

STOP = frozenset("""
a an the is are was were what which who whom how why when where of in on at
to for from by with and or not do does did i my me you your it its this that
these those there have has had be been can could would should will about as
if than then so
""".split())


# -- dates -----------------------------------------------------------------

def parse_date(text):
    """A full YYYY-MM-DD / YYYY/MM/DD string, or None."""
    if not text:
        return None
    match = _DATE.fullmatch(str(text).strip())
    if not match:
        return None
    year, _, month, day = match.groups()
    return (int(year), int(month), int(day))


def find_date(text):
    """The first date embedded in text, or None (same scan as Rust)."""
    match = _DATE.search(str(text or ""))
    if not match:
        return None
    year, _, month, day = match.groups()
    return (int(year), int(month), int(day))


def days_from_civil(date):
    """Days since 1970-01-01, Howard Hinnant's civil algorithm."""
    year, month, day = date
    y = year - 1 if month <= 2 else year
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (month - 3 if month > 2 else month + 9) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _date_of(explicit, text):
    return parse_date(explicit) or find_date(text)


def date_bucket(question, doc, question_date=None, doc_date=None):
    q = _date_of(question_date, question)
    d = _date_of(doc_date, doc)
    if q is None and d is None:
        return 8 if (question_date or doc_date) else 0
    if q is None or d is None:
        return 0
    target = find_date(question)
    if target is not None and target == d:
        return 7
    diff = days_from_civil(d) - days_from_civil(q)
    if diff > 0:
        return 6
    days = -diff
    if days <= 1:
        return 1
    if days <= 7:
        return 2
    if days <= 31:
        return 3
    if days <= 365:
        return 4
    return 5


# -- speaker ---------------------------------------------------------------

def speaker_target(question):
    q = str(question or "").lower()
    assistant = any(c in q for c in (
        "you said", "you told", "you mentioned", "your advice",
        "you recommend", "did you", "have you"))
    user = any(c in q for c in (
        "i said", "i told", "i mentioned", "my ", " i ", "did i",
        "have i", "i've", "i'm"))
    if assistant and not user:
        return 2
    if user and not assistant:
        return 1
    return 0


def doc_speaker(doc, speaker=None):
    if speaker:
        low = str(speaker).lower()
        if "user" in low or low == "human":
            return 1
        if "assistant" in low or low in ("ai", "bot"):
            return 2
    found = 0
    for line in str(doc or "").splitlines()[:40]:
        low = line.strip().lower()
        if not low.startswith("#"):
            continue
        if "assistant" in low:
            found = 2
        elif "user" in low or "human" in low:
            found = 1
    return found


def speaker_bucket(question, doc, speaker=None):
    want = speaker_target(question)
    got = doc_speaker(doc, speaker)
    if want == 0 or got == 0:
        return 0
    return 1 if want == got else 2


# -- qtype -----------------------------------------------------------------

def qtype(question):
    q = str(question or "").lower()
    starts = lambda words: any(q.startswith(w) for w in words)  # noqa: E731
    if ("how long" in q or "how many days between" in q
            or "duration" in q or "how old" in q):
        return 6
    if starts(("when", "what date", "which year", "what day", "what time")) \
            or " what date" in q or " which year" in q:
        return 0
    if starts(("how many", "how much")) or " total " in q \
            or q.startswith("total ") or " average " in q:
        return 1
    if starts(("who", "whose", "whom")):
        return 2
    if starts(("where",)):
        return 3
    if ("prefer" in q or "favorite" in q or "favourite" in q
            or "like better" in q):
        return 4
    if starts(("did", "do", "does", "is", "are", "was", "were", "have", "has",
               "can", "could", "should", "would", "will", "am")):
        return 5
    return 7


def _has_digit(text):
    return any(c.isdigit() for c in str(text or ""))


def _has_time_unit(text):
    t = str(text or "").lower()
    return any(u in t for u in ("day", "week", "month", "year", "hour"))


def _has_proper_noun(text):
    for word in re.findall(r"[^\W_]+", str(text or "")):
        if len(word) >= 2 and word[0].isupper() and word[1].islower():
            return True
    return False


def qtype_supported(kind, doc):
    if kind == 0:
        return find_date(doc) is not None or _has_time_unit(doc)
    if kind == 1:
        return _has_digit(doc)
    if kind in (2, 3):
        return _has_proper_noun(doc)
    if kind == 4:
        d = str(doc or "").lower()
        return any(w in d for w in ("prefer", "favorite", "favourite", "like",
                                    "love", "enjoy"))
    if kind == 5:
        d = str(doc or "").lower()
        return any(w in d for w in ("yes", "no", "did", "not", "never", "always"))
    if kind == 6:
        return _has_time_unit(doc)
    return bool(tokenize(doc)) or _has_digit(doc) or _has_proper_noun(doc)


def qtype_bucket(question, doc):
    kind = qtype(question)
    return kind if qtype_supported(kind, doc) else 8 + kind


# -- unit ------------------------------------------------------------------

UNIT_DAY, UNIT_WEEK, UNIT_MONTH, UNIT_YEAR, UNIT_HOUR = 1, 2, 4, 8, 16
UNIT_MONEY, UNIT_PERCENT, UNIT_DISTANCE, UNIT_MASS, UNIT_COUNT = 32, 64, 128, 256, 512
UNIT_TIME = UNIT_DAY | UNIT_WEEK | UNIT_MONTH | UNIT_YEAR | UNIT_HOUR


def unit_mask(text):
    low = str(text or "").lower()
    mask = 0

    def has(words):
        return any(w in low for w in words)

    if has((" day", " days", "daily")):
        mask |= UNIT_DAY
    if has((" week", " weeks", "weekly")):
        mask |= UNIT_WEEK
    if has((" month", " months", "monthly")):
        mask |= UNIT_MONTH
    if has((" year", " years", "annual", "yearly")):
        mask |= UNIT_YEAR
    if has((" hour", " hours", "hrs")):
        mask |= UNIT_HOUR
    if has(("$", " dollar", " usd", "eur", "€", "£", "how much")):
        mask |= UNIT_MONEY
    if has(("%", " percent")):
        mask |= UNIT_PERCENT
    if has((" km", " kilometer", " kilometre", " mile", " meter", " metre")):
        mask |= UNIT_DISTANCE
    if has((" kg", " kilogram", " pound", " lbs", " grams")):
        mask |= UNIT_MASS
    if _has_digit(low):
        mask |= UNIT_COUNT
    return mask


def unit_bucket(question, doc):
    q = unit_mask(question)
    d = unit_mask(doc)
    q_real = q & ~UNIT_COUNT
    d_real = d & ~UNIT_COUNT
    if bin(d_real).count("1") > 1:
        return 6
    if q_real and q_real & d_real:
        return 1
    if q_real and d_real:
        return 2 if (q_real & UNIT_TIME and d_real & UNIT_TIME) else 3
    if q_real and d & UNIT_COUNT:
        return 4
    if not q_real and d_real:
        return 5
    return 0


# -- validity --------------------------------------------------------------

def validity_bucket(question, doc, question_date=None, doc_date=None):
    text = str(doc or "").lower()

    def has(cues):
        return any(c in text for c in cues)

    current = has(("currently", " now ", "still", "these days", "at present",
                   "right now", " as of "))
    past = has(("used to", "previously", "no longer", "back then",
                "at the time", " in the past", "before "))
    update = has(("changed to", "moved to", "switched to", "updated", "is now",
                  "turned into", "instead of"))
    conflict = has(("however", "actually", "instead", "but "))
    q = _date_of(question_date, question)
    d = _date_of(doc_date, doc)
    recent = bool(q and d and abs(days_from_civil(q) - days_from_civil(d)) <= 31)
    if current and past:
        return 5
    if update:
        return 3
    if current or recent:
        return 1
    if past:
        return 2
    if conflict:
        return 4
    return 0


# -- coverage --------------------------------------------------------------

def tokenize(text):
    """The Rust `token::tokenize` contract for Latin text: word runs,
    lowercased, length >= 2."""
    return [w for w in _WORD.findall(str(text or "").lower()) if len(w) >= 2]


def content_tokens(text):
    return [t for t in tokenize(text) if t not in STOP]


def coverage_bucket(question, doc):
    wanted = content_tokens(question)
    if not wanted:
        return 0
    have = tokenize(doc)
    matched = sum(1 for w in wanted if w in have)
    ratio = matched / float(len(wanted))
    q = " ".join(str(question or "").lower().split())
    d = " ".join(str(doc or "").lower().split())
    if q and q in d:
        return 5
    if matched == 0:
        return 0
    if ratio < 1.0 / 3.0:
        return 1
    if ratio < 2.0 / 3.0:
        return 2
    if ratio < 1.0:
        return 3
    return 4


# -- the feature vector ----------------------------------------------------

def feature_buckets(question, doc, question_date=None, doc_date=None,
                    speaker=None):
    """All six buckets, in FEATURE_NAMES order."""
    return [
        date_bucket(question, doc, question_date, doc_date),
        speaker_bucket(question, doc, speaker),
        qtype_bucket(question, doc),
        unit_bucket(question, doc),
        validity_bucket(question, doc, question_date, doc_date),
        coverage_bucket(question, doc),
    ]


HEURISTIC_WEIGHTS = (
    (0.0, 0.60, 0.45, 0.30, 0.15, 0.05, -0.20, 0.80, 0.0),
    (0.0, 0.35, -0.45),
    (0.35, 0.35, 0.25, 0.25, 0.20, 0.15, 0.25, 0.10,
     -0.10, -0.10, -0.15, -0.15, -0.10, -0.05, -0.10, -0.05),
    (0.0, 0.45, 0.25, -0.40, -0.10, 0.0, -0.05),
    (0.0, 0.30, -0.15, 0.35, -0.20, 0.0),
    (0.0, 0.10, 0.20, 0.35, 0.45, 0.60),
)


def heuristic_score(question, doc, question_date=None, doc_date=None,
                    speaker=None):
    buckets = feature_buckets(question, doc, question_date, doc_date, speaker)
    return sum(HEURISTIC_WEIGHTS[i][b] for i, b in enumerate(buckets))


def load_fixtures(path=FIXTURES):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
