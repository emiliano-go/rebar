"""Preference text helpers: words, stems, entities and value cleanup.

Split out of preference_profile so each module stays reviewable. Everything
here is ordinary-English text processing over a person's own turns; the
profile miner, store and selection stay in preference_profile, which
re-exports these names unchanged.
"""
from __future__ import annotations

import re
# ---- text helpers -------------------------------------------------------

# Unicode letters, not just ASCII: a profile is the person's own words, and
# a non-English turn (or a name with accents) must yield terms too.  The
# pattern is the ordinary "word" shape of the ``re`` module: a run of
# letters/digits, optionally followed by one apostrophe-joined suffix.
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)

# Function words: they carry syntax, not the thing a person cares about.
STOP = frozenset("""
a about above after again against all also am an and any are as at be
because been before being below between both but by can could did do does
doing down during each else few for from further get got had has have having
he her here hers herself him himself his how i if in into is it its itself
just let like made make many may me might more most much must my myself
need new no nor not now of off on once only or other our ours ourselves out
over own same she should since so some such than that the their theirs them
themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would
you your yours yourself yourselves
i'm i've i'd i'll i'm we're we've we'd we'll they're they've they'd they'll
it's that's there's what's here's he's she's don't doesn't didn't can't
won't wouldn't couldn't shouldn't isn't aren't wasn't weren't
""".split())

# Words that are about the act of talking rather than its subject.
GENERIC = frozenset("""
thing things stuff something anything lot bit kind sort way ways
good great nice really pretty quite maybe perhaps actually basically
generally usually often sometimes always never
""".split())


def words(text):
    return _WORD.findall(str(text or "").lower())


def content_tokens(text):
    return [w for w in words(text)
            if w not in STOP and w not in GENERIC and len(w) > 1]


_SUFFIXES = ("ing", "edly", "ed", "ly", "est", "er", "es", "s")


def stem(tok):
    """Crude, symmetric stem: fold the common inflections, then 5 chars.

    Symmetry is what matters: both the profile and the question run through
    this function, so edit/editing and charge/charging meet even though the
    result is not a dictionary word.
    """
    t = str(tok or "").lower()
    for suf in _SUFFIXES:
        if len(t) >= (4 if suf == "s" else 5) and t.endswith(suf):
            t = t[:-len(suf)]
            break
    # "bake"/"baking", "use"/"using", "cake"/"cakes" only meet if the silent
    # final e is folded after the suffix is removed.
    if len(t) >= 3 and t.endswith("e"):
        t = t[:-1]
    if len(t) > 3 and t[-1] == t[-2] and t[-1].isalpha():
        t = t[:-1]                      # running -> runn -> run
    return t[:5]


def stems(tokens):
    return {stem(t) for t in tokens}


def soft_match(a, b):
    """Two stems agree when equal or one is a prefix of the other (>= 4)."""
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return False


def soft_overlap(xs, ys):
    hits = set()
    for x in xs:
        for y in ys:
            if soft_match(x, y):
                hits.add(x)
                break
    return hits


_ABBREV = re.compile(r"\b(?:mr|mrs|ms|dr|st|vs|etc|e\.g|i\.e|approx|no)\.$", re.I)


def sentence_split(text):
    """Sentence-ish units, keeping abbreviations and decimals together."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    parts, cur = [], ""
    for piece in re.split(r"(?<=[.!?])\s+", text):
        if cur and _ABBREV.search(cur):
            cur = cur + " " + piece
            continue
        if cur:
            parts.append(cur)
        cur = piece
    if cur:
        parts.append(cur)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out


# ---- entities ----------------------------------------------------------

_COMMON_CAP = frozenset("""
i i'm i've i'd i'll we're we've we'd we'll they're they've they'd they'll
it's that's there's what's here's he's she's you're you've you'd you'll
the a an this that these those my our your their its
can could do does did how what when where which who why would should will
is are was were be been if then there here thanks thank also but and so
for in on at as of to with from by it we you they he she no yes okay ok
let's maybe sure great good nice
""".split())

_PROPER = re.compile(
    r"(?<![\w'])[A-Z][\w&+.'-]*(?:\s+(?:[A-Z][\w&+.'-]*|\d[\w-]*))*")
_TECHY = re.compile(r"\b(?:[a-z]+[A-Z][\w]*|\d+[A-Za-z]+|[A-Za-z]*\d[A-Za-z0-9]*)\b")
_QUOTED = re.compile(r"[\"\u201c]([^\"\u201d]{2,50})[\"\u201d]")
_DETERMINER = re.compile(r"^(?:my|the|a|an|this|that|these|those|our|your)\s+", re.I)


def entities(text):
    """Concrete names in a turn: products, places, tools, titles.

    A preference answer is only personal if it names the person's own
    things, so these are kept on every item and used both for matching and
    for the evidence sentence.
    """
    out = []
    for m in _PROPER.finditer(str(text or "")):
        # A capitalised run can cross a sentence boundary ("... A7R IV. Can
        # you recommend ..."): the entity is the run inside one sentence,
        # never the next sentence's opener.
        phrase = re.split(r"(?<=[.!?])\s+", m.group(0))[0]
        phrase = _DETERMINER.sub("", phrase.strip(" .,;:!?'\""))
        if not phrase:
            continue
        first = phrase.split()[0].lower()
        if first in _COMMON_CAP or phrase.lower() in _COMMON_CAP:
            continue
        if len(phrase) < 2:
            continue
        out.append(phrase)
    out += [q for q in _QUOTED.findall(str(text or ""))]
    out += [m.group(0) for m in _TECHY.finditer(str(text or ""))
            if not m.group(0).isdigit()]
    uniq = tuple(dict.fromkeys(out))
    # "Sony A7R IV" also matches the inner "A7R": keep the longest name.
    return tuple(p for p in uniq
                 if not any(p != o and p.lower() in o.lower() for o in uniq))


# ---- clause and value cleanup -----------------------------------------

_VALUE_CUT = re.compile(
    r",\s*(?:and|but|so|because|which|while)\b"
    r"|\s+(?:but|because|so that|which|while|whereas)\s+"
    r"|\s+and\s+(?:i|we|it|they|my|our)\b"
    r"|\s+and\s+(?:for|to|in|on|at|with|about|from|of|then)\b", re.I)

# A stated preference often runs into the request that follows it ("I love
# making yogurt in it, can you give me a recipe?").  The request is not part
# of the preference, so it is cut like any other clause boundary.
_REQUEST_TAIL = re.compile(
    r"[,;]\s*(?:can|could|would|will|do|does|did|is|are|what|how|why|where|"
    r"when|who|any|maybe|also)\b"
    r"|\s+(?:can|could|would|will) you\b"
    r"|\s+(?:do|does|did) (?:you|any)\b", re.I)

_FILLER = re.compile(
    r"^(?:also |just |really |actually |maybe |perhaps |i think |i guess |"
    r"i suppose |honestly |so )+", re.I)

# A statement often opens with the frame of the request rather than its
# object ("I'm looking for a recipe for ...").  The frame is conversation,
# not the thing the person cares about, so the fallback keeps the object.
_FRAME = re.compile(
    r"^(?:i'm|i am|i was|i've been|i have been|i've|i just|i also|i)\s+"
    r"(?:looking for|searching for|thinking about|thinking of|planning|"
    r"considering|trying|hoping|working on|excited about|curious about|"
    r"wondering about|interested in|in need of|after)\s+", re.I)
_CLAUSE_START = re.compile(r"\b(?:i|i'm|i've|i'll|i'd|we|we're|we've)\b", re.I)
_META = re.compile(
    r"^(?:that's|that is|thanks|thank you|okay|ok|great|sounds|got it|"
    r"nice|wow|perfect|awesome|sure|yes|no)\b", re.I)
_TRAIL = re.compile(r"\s+(?:though|anyway|honestly|lol|haha)\s*$", re.I)


def clean_value(s):
    s = _VALUE_CUT.split(str(s or ""))[0]
    s = _REQUEST_TAIL.split(s)[0]
    s = _FILLER.sub("", s.strip())
    s = _FRAME.sub("", s.strip())
    m = _CLAUSE_START.search(s)
    if m and m.start() > 0:
        s = s[:m.start()]
    s = _TRAIL.sub("", s)
    # A family captures from its cue to the end of the clause, so the span
    # often opens with the glue that joined it to the cue ("... of making a
    # cake", "... for a colleague's party") and closes with a dangling
    # preposition.  Neither is part of the thing the person named.
    s = _LEAD_GLUE.sub("", s.strip())
    s = s.strip(" .,;:!?-\u2014")
    s = re.sub(r"\s+", " ", s)
    toks = s.split()[:24]
    while toks and toks[-1].lower() in {"that", "which", "and", "or", "the",
                                       "a", "an", "to", "of", "in", "for",
                                       "with", "my", "your", "is", "are",
                                       "during", "from", "by", "as", "at",
                                       "on", "about"}:
        toks.pop()
    return " ".join(toks)


# The frame of a question is conversation, not content: "can you suggest
# some more ..." asks about what follows.  Stripping it iteratively leaves
# the object the person asked about, which is what the profile keeps.
_QFRAME = frozenset("""
can could would will do does did is are was were should what which where
when who why how any some please give show tell recommend suggests suggest
find help i you we me my our have has had there it think might maybe perhaps
also just really actually more about on in for to of the a an and or be
""".split())


def question_body(sent):
    """A question turn's object, with the ask framing removed."""
    s = str(sent or "").strip().rstrip("?").strip()
    prev = None
    while prev != s:
        prev = s
        head = s.split(None, 1)
        if not head or head[0].lower().strip(",.") not in _QFRAME:
            break
        s = head[1] if len(head) > 1 else ""
    s = re.sub(r"\b(?:please|thanks|thank you|for me)\s*$", "", s,
               flags=re.I).strip()
    return clean_value(s)


_LEAD_GLUE = re.compile(
    r"^(?:(?:of|for|to|that|then|and|but|so|as|in|on|at|with|about|from|by)"
    r"\s+)+", re.I)


_POSS_BAD = re.compile(
    r"\b(?:is|are|was|were|be|been|being|have|has|had|will|would|can|could|"
    r"should|do|does|did|go|goes|went|get|gets|got|make|makes|made|want|"
    r"need|think|feel|look|like|love|hate|try|keep|manage|finish|use|using)\b",
    re.I)

# Heads that name the act of talking or a passing abstraction rather than a
# thing: "my most productive times", "my mind", "my design" are not
# possessions a recommendation can build on.
_POSS_ABSTRACT = frozenset("""
time times mind way thing stuff lot bit day days week weeks month year years
idea ideas design team friend area task tasks project schedule work life
people person part side place point sense matter reason chance moment while
""".split())


def possession_ok(value):
    """A possessive worth keeping: a concrete thing, not a clause fragment."""
    toks = str(value or "").split()
    if not toks or len(toks) > 5:
        return False
    if _POSS_BAD.search(value):
        return False
    if toks[-1].lower() in _POSS_ABSTRACT:
        return False
    if all(t.lower().strip(".,") in _POSS_ABSTRACT for t in toks):
        return False
    if toks[-1].lower().endswith("ly"):
        return False
    return True


def is_meta(s):
    return bool(_META.match(str(s or "").strip()))


# A value made only of these carries no preference: they are the verbs and
# fillers of the request ("I enjoy to use it"), not its object.
_LIGHT = frozenset("""
use get make do go know think try want like have need mind something
anything thing stuff more some lot bit really very also just
""".split())


def is_informative(value):
    """True when a cleaned value names something beyond light verbs."""
    return bool(set(content_tokens(value)) - _LIGHT)


_CONTEXT_PATS = [
    re.compile(r"\b((?:before|by|after|around|until)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm))", re.I),
    re.compile(r"\b(in|at|near|to)\s+([A-Z][A-Za-z .'-]{2,30})"),
    re.compile(r"\b((?:because|since|as)\s+[^.;!?]{3,70})", re.I),
    re.compile(r"\b(for\s+(?:my|our|the)\s+[^.;!?]{2,40})", re.I),
]


def context_of(sentence):
    """The circumstances around a statement: when, where, why, for what.

    Kept separate from the value so an answer can say "on weekdays" or
    "because of a sore knee" without those words becoming part of the
    preference itself.
    """
    bits = []
    for pat in _CONTEXT_PATS:
        for m in pat.finditer(sentence):
            bits.append(re.sub(r"\s+", " ", m.group(0)).strip())
    return "; ".join(dict.fromkeys(bits))[:160]
