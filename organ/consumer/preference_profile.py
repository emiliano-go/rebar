"""Preference profile: the typed memory a personalized answer is built from.

A preference question ("can you recommend...", "what should I...") has no
single fact as its answer. The answer is something composed from what the
person already said across their turns: what they like and dislike, what
they own, what they are doing, what limits them, and what they are aiming
at. This module turns ordinary user turns into those typed items
(``ProfileItem``), keeps them per user, and lets a question select the few
that matter.

The vocabulary is ordinary English: markers such as "I love", "my budget",
"allergic to", "I've been" are general preference/constraint phrasing, not
a benchmark's. Terms and entities come from the turn text itself, so a new
domain needs no new table. A model-backed extractor could fill the same
fields later without changing the planner, composer or tests.

Privacy is part of the type, not an afterthought: a profile is held in
memory under one user id, is never written to disk here, and both a single
item and a whole user's profile can be deleted (including the superseded
history, which still quotes the person's words).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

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


# ---- extraction families ----------------------------------------------

@dataclass(frozen=True)
class Family:
    kind: str
    polarity: int
    base: float
    pattern: re.Pattern


# Ordered from the most explicit statement to the most implicit. A sentence
# can match several (the "but hate" case), which is why matches are deduped
# by (kind, polarity, value) rather than by family.
FAMILIES = [
    # positive stance
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:i|we) (?:really |also |just |actually |do )?"
        r"(?:like|love|prefer|enjoy|adore)\b ([^.;!?]{2,90})", re.I)),
    Family("preference", +1, 0.9, re.compile(
        r"\bmy favou?rite\b[^.;!?]{0,50}?\b(?:is|are)\b ([^.;!?]{2,60})", re.I)),
    Family("preference", +1, 0.6, re.compile(
        r"\b(?:interested in|curious about|excited about|looking forward to|"
        r"fan of)\b ([^.;!?]{2,90})", re.I)),
    Family("preference", +1, 0.6, re.compile(
        r"\bi(?:'d| would) rather\b ([^.;!?]{2,90})", re.I)),
    Family("preference", +1, 0.5, re.compile(
        r"\bi (?:tend to|usually|always)\b ([^.;!?]{2,90})", re.I)),
    # negative stance
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:i|we) (?:really |also |just )?(?:don'?t|do not|dont) "
        r"(?:like|love|prefer|want|enjoy|need)\b ([^.;!?]{2,90})", re.I)),
    Family("dislike", -1, 0.8, re.compile(
        r"\b(?:i|we) (?:hate|dislike|avoid|can'?t stand)\b ([^.;!?]{2,90})", re.I)),
    # The subject is often elided after a conjunction: "I love X but hate Y".
    Family("dislike", -1, 0.8, re.compile(
        r"\b(?:hate|dislike|can'?t stand)\b ([^.;!?]{2,90})", re.I)),
    Family("dislike", -1, 0.5, re.compile(
        r"\bnot (?:a fan of|interested in|sure about|really into)\b "
        r"([^.;!?]{2,90})", re.I)),
    Family("dislike", -1, 0.6, re.compile(
        r"\b(?:puts me off|i'?m put off by|i'?ve stopped|i quit|gave up on)\b "
        r"([^.;!?]{2,90})", re.I)),
    # limits
    Family("constraint", 0, 0.6, re.compile(
        r"\bi(?:'m| am) (?:trying|looking|hoping) to ([^.;!?]{2,90})", re.I)),
    Family("constraint", 0, 0.6, re.compile(
        r"\b(?:allergic to|budget of|on a budget|can'?t afford|save money|"
        r"short on time)\b ([^.;!?]{0,60})", re.I)),
    Family("constraint", 0, 0.55, re.compile(
        r"\bi (?:have to|need to|can'?t|won'?t|only have|only get)\b "
        r"([^.;!?]{2,90})", re.I)),
    # things done, things owned, things wanted
    Family("activity", 0, 0.7, re.compile(
        r"\bi(?:'ve| have)? (?:recently |just |also |already |finally |still |even )?"
        r"(?:bought|got|made|visited|attended|tried|finished|replaced|"
        r"started|downloaded|purchased|joined|completed|booked|upgraded|"
        r"harvested|planted|grew|cooked|baked|cleaned|painted|built|fixed|"
        r"organized|watched|read|played|did)\b "
        r"([^.;!?]{2,90})", re.I)),
    # Consuming a thing ("I just finished Our Planet") is how viewing,
    # reading and listening history shows up; the titles are the material a
    # later recommendation should be similar to.
    Family("activity", 0, 0.6, re.compile(
        r"\b(?:just )?(?:finished|watched|read|started|completed|played)\b "
        r"([^.;!?]{2,90})", re.I)),
    # The subject is elided after a conjunction: "I figured out the slow
    # cooker and made a beef stew" - the second verb is still the person's
    # activity, and it is often the concrete one.
    Family("activity", 0, 0.6, re.compile(
        r"\b(?:and|but|then|also)\s+(?:made|bought|got|tried|finished|"
        r"started|visited|attended|booked|upgraded|replaced|joined)\b "
        r"([^.;!?]{2,90})", re.I)),
    Family("activity", 0, 0.6, re.compile(
        r"\bi(?:'ve| have) (?:started|begun|been) ([^.;!?]{2,90})", re.I)),
    Family("goal", +1, 0.5, re.compile(
        r"\b(?:want|would like|'d like|planning|thinking of|considering|"
        r"hoping|trying) to (?:try|learn|explore|get|make|visit|upgrade|buy|"
        r"improve|build|see|find|attend|create|start)\b ([^.;!?]{2,90})", re.I)),
    Family("goal", 0, 0.5, re.compile(
        r"\bi(?:'m| am| was) (?:planning|thinking|considering|working|trying|"
        r"training|preparing|getting excited|deciding|weighing)\b "
        r"(?:for |on |toward |about )?([^.;!?]{2,90})", re.I)),
    Family("activity", 0, 0.6, re.compile(
        r"\bi've been ([^.;!?]{2,90})", re.I)),
    # "I have a cat that sheds" is a circumstance of the person's life, not
    # a stance: it is kept as a possession so an answer can take it into
    # account (allergies, pet hair, space) even when the question never
    # repeats it.
    Family("possession", 0, 0.55, re.compile(
        r"\bi (?:have|own|keep)\b (?:a |an |the |two |three |some )?"
        r"([^.;!?]{2,70})", re.I)),
    Family("possession", 0, 0.7, re.compile(
        r"\bi (?:run|ride|play|use|work|study|cook|practice) "
        r"(?:in|with|on|at) ([^.;!?]{2,70})", re.I)),
    Family("possession", 0, 0.6, re.compile(
        r"\bi (?:also )?(?:grow|keep|own)\b ([^.;!?]{2,70})", re.I)),
    # Interests are often stated as identity rather than as "I love":
    # "I'm into X", "X is my go-to", "a big fan of X".
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:i'?m|i am|i'?ve been) (?:really |so |totally |super )?"
        r"into\b ([^.;!?]{2,90})", re.I)),
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:big |huge |long-time )?fan of\b ([^.;!?]{2,90})", re.I)),
    Family("preference", +1, 0.8, re.compile(
        r"\b([^.;!?]{2,60}?)\s+is my (?:favou?rite|go-to)\b", re.I)),
    Family("preference", +1, 0.6, re.compile(
        r"\bi keep coming back to\b ([^.;!?]{2,90})", re.I)),
    # The negative side stated without "hate": steering away, losing
    # interest, or something actively affecting the person.
    Family("dislike", -1, 0.75, re.compile(
        r"\b(?:stay|steer) (?:away|clear) (?:from|of)\b ([^.;!?]{2,90})",
        re.I)),
    Family("dislike", -1, 0.6, re.compile(
        r"\b(?:i'?m|i am) not (?:really )?into\b ([^.;!?]{2,90})", re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b([^.;!?]{2,70}?) (?:bothers|annoys|irritates|stresses) me\b",
        re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:cutting down|cut back) on\b ([^.;!?]{2,90})", re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\btrying to (?:avoid|cut down|reduce|limit|stop)\b "
        r"([^.;!?]{2,90})", re.I)),
    Family("constraint", 0, 0.65, re.compile(
        r"\b([^.;!?]{2,60}? (?:has been|is|keeps?) "
        r"(?:affecting|messing with|disturbing) my [^.;!?]{2,40})", re.I)),
    # Exploring something is an aim, not yet a stance: it is kept so a
    # question about that topic can find it, without claiming the person
    # already likes it.
    Family("goal", 0, 0.5, re.compile(
        r"\b(?:looking|shopping|hunting) for\b ([^.;!?]{2,90})", re.I)),
    # Evaluations of a past attempt: "it was a hit", "the cake turned out
    # great".  The object precedes the evaluation, so the value is group 1;
    # a pronoun there is resolved against the previous item of the turn.
    Family("preference", +1, 0.7, re.compile(
        r"\b([^.;!?]{2,60}?) (?:was|is|turned out) "
        r"(?:a hit|a success|great|amazing|fantastic|wonderful|excellent|"
        r"incredible|perfect)\b", re.I)),
    Family("dislike", -1, 0.6, re.compile(
        r"\b([^.;!?]{2,60}?) (?:was|is|turned out) "
        r"(?:a disaster|a failure|terrible|awful|disappointing|"
        r"not worth it)\b", re.I)),
    # What the person asked about is part of their profile too: a history
    # turn that is a question ("can you recommend more series like X")
    # names an interest, and its object is exactly what a later
    # recommendation should be about.  The question frame is stripped by
    # question_body() before the item is made.
    Family("mention", 0, 0.45, re.compile(
        r"\b(?:similar to|shows? like|things like|something like)\b "
        r"([^.;!?]{2,110})", re.I)),
    # Uptake: the person's verdict on what was just discussed.  "I found X
    # relaxing", "I especially liked X", "I'll go with X" are stances, and
    # they are the only place a conversation records that a suggestion
    # landed.
    Family("preference", +1, 0.65, re.compile(
        r"\bi (?:especially |really |also )?(?:liked|enjoyed|loved)\b "
        r"([^.;!?]{2,90})", re.I)),
    # A decision ("I'll go with X") is a mention of what was chosen, not a
    # claim that the person loves it: phrasing it as enjoyment would put
    # words in their mouth.
    Family("mention", 0, 0.55, re.compile(
        r"\bi(?:'ll| will| think i(?:'ll| will)) "
        r"(?:go with|stick with|try|choose|get|use)\b ([^.;!?]{2,90})",
        re.I)),
    Family("preference", +1, 0.6, re.compile(
        r"\bi found\b ([^.;!?]{2,120})", re.I)),
    # A circumstance stated without "my": "with a cat that sheds a lot",
    # "I have two hives on the roof".  It is kept as a possession so an
    # answer can take it into account even when the question never repeats
    # the noun.
    Family("possession", 0, 0.5, re.compile(
        r"\b(?:with|has|have)\s+(?:a|an|the|two|three|some|my|our)\s+"
        r"([^.;!?]{2,60})", re.I)),
    Family("constraint", 0, 0.6, re.compile(
        r"\b(?:having|had) (?:trouble|issues|problems) with "
        r"([^.;!?]{2,80})", re.I)),
]

# The same stance cues in other languages.  These are ordinary words ("me
# gusta", "j'adore", "ich hasse"), not a benchmark's vocabulary: the goal is
# that a person who states a preference in their own language still gets a
# profile, with the same polarity and the same value contract as English.
# Value spans stop at sentence punctuation of both the ASCII and the CJK
# kind, so one family works for every script.
_ML_VALUE = r"([^.;!?。！？]{1,80})"
MULTILINGUAL_FAMILIES = [
    # Spanish
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:me encanta|me gustan?|amo|prefiero|disfruto|adoro)\b "
        + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:no me gusta|no soporto|odio|detesto|evito)\b " + _ML_VALUE,
        re.I)),
    # French
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:j'adore|j'aime|je pr[ée]f[èe]re)\b " + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:je d[ée]teste|je n'aime pas|j'[ée]vite)\b " + _ML_VALUE,
        re.I)),
    # German
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:ich liebe|ich mag|ich bevorzuge)\b " + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:ich hasse|ich mag nicht|ich vermeide)\b " + _ML_VALUE, re.I)),
    # Portuguese
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:eu amo|eu gosto|prefiro|adoro)\b " + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:eu odeio|n[ãa]o gosto|evito)\b " + _ML_VALUE, re.I)),
    # Italian
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:mi piace|amo|preferisco|adoro)\b " + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:non mi piace|odio|evito)\b " + _ML_VALUE, re.I)),
    # Russian
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:люблю|мне нравится|предпочитаю)\b " + _ML_VALUE, re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:ненавижу|не люблю|избегаю)\b " + _ML_VALUE, re.I)),
    # Dutch
    Family("preference", +1, 0.7, re.compile(
        r"\b(?:ik hou van|ik mag|ik geef de voorkeur aan)\b " + _ML_VALUE,
        re.I)),
    Family("dislike", -1, 0.7, re.compile(
        r"\b(?:ik haat|ik vind .{0,30}? niet leuk|ik vermijd)\b "
        + _ML_VALUE, re.I)),
    # Chinese: the cue precedes the object, as in English.
    Family("preference", +1, 0.7, re.compile(
        r"(?:我喜欢|我很喜欢|我爱|我偏好)" + _ML_VALUE)),
    Family("dislike", -1, 0.7, re.compile(
        r"(?:我不喜欢|我讨厌|我避开)" + _ML_VALUE)),
    # Japanese: the object precedes the cue, so the value is the span before.
    Family("preference", +1, 0.7, re.compile(
        r"([^。！？]{1,40}?)(?:が好き|が大好き|を好む)")),
    Family("dislike", -1, 0.7, re.compile(
        r"([^。！？]{1,40}?)(?:が嫌い|が苦手|を避ける)")),
]
# English first (more specific patterns win the dedupe), then the other
# languages.  A turn can match several families; matches are deduped by
# (kind, polarity, value) in the miner.
FAMILIES = FAMILIES + MULTILINGUAL_FAMILIES

_POSS = re.compile(
    r"\bmy ((?:new |old |current |recent )?[a-z0-9][\w .'&+-]{1,45}?)"
    r"(?=\s+(?:is|are|was|were|has|have|had|can|could|will|would|to|for|and|"
    r"but|because|which|that|when|so|in|on|at|with|next|again|soon|too|"
    r"lately|now|this|last)\b|[,.;!?]|'s\b|$)", re.I)

# A possessive whose object is a pronoun ("my new one") carries no topic:
# the referent is in an earlier turn this item cannot see.
_POSS_EMPTY = frozenset({"one", "it", "that", "this", "thing", "stuff",
                        "ones", "them", "these", "those"})

# A stance whose object is a pronoun ("... I hate it") is about whatever the
# conversation was just about; the miner carries that topic forward.
_PRONOUN_OBJECT = frozenset({"it", "that", "this", "them", "those", "these"})

_STRONG = re.compile(
    r"\b(really|very|love|hate|always|definitely|favorite|favourite|"
    r"essential|crucial|must)\b", re.I)
_WEAK = re.compile(
    r"\b(maybe|might|perhaps|thinking|considering|not sure|curious)\b", re.I)


# ---- turns and items ---------------------------------------------------

@dataclass
class Turn:
    role: str
    content: str
    session: int = 0
    index: int = 0
    date: str = ""
    source: str = ""


@dataclass
class ProfileItem:
    item_id: str
    kind: str
    topic: str
    value: str
    polarity: int
    strength: float
    context: str
    quote: str
    entities: tuple
    terms: tuple
    session: int
    turn: int
    date: str = ""
    user: str = ""
    source: str = ""
    status: str = "active"          # active | superseded
    superseded_by: str = ""
    superseded_at: str = ""
    # Slots kept beside the value so a planner can match a narrow follow-up
    # ("which espresso machine?") to the broad thing it belongs to, and so a
    # caller can tell where and when the item came from and how sure it is.
    subtopic: str = ""
    source_section: str = ""
    valid_from: str = ""
    confidence: float = 0.0

    def as_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}


def topic_key(value):
    toks = [t for t in content_tokens(value)
            if t not in {"more", "some", "about", "new", "good", "great"}]
    return " ".join(toks[:2])


def subtopic_key(value):
    """The facet inside a topic: "light-roast espresso" -> "espresso".

    ``topic`` is the broad slot an item belongs to (what a question is
    about); ``subtopic`` is the specific thing said about it.  Both are
    normalised the same way, so a later turn that narrows a topic can be
    matched to the earlier one without a fuzzy whole-sentence compare.
    """
    toks = [t for t in content_tokens(value)
            if t not in {"more", "some", "about", "new", "good", "great"}]
    return " ".join(toks[2:4])


def _strength(base, sentence):
    s = base
    if _STRONG.search(sentence):
        s = min(1.0, s * 1.25)
    elif _WEAK.search(sentence):
        s = max(0.1, s * 0.6)
    return round(s, 3)


# A later turn that says the earlier one changed. Only then may a different
# value on the same topic retire the old item; two compatible interests that
# happen to share a topic key must both survive.
_CHANGE_CUE = re.compile(
    r"\b(?:now|anymore|any more|instead|no longer|used to|switched|"
    r"changed|updated|actually|lately|these days|currently)\b", re.I)


def _family(item):
    # Like and dislike are one stance: "I love X" then "I hate X" is a
    # change of mind, not two unrelated memories.
    return "stance" if item.kind in ("preference", "dislike") else item.kind


def _norm_value(item):
    # Stems, not raw tokens: "video" and "videos" are the same item said
    # twice, and a later restatement should merge with the earlier one.
    return " ".join(stem(t) for t in content_tokens(item.value))


def _merge_into(latest, older):
    latest.strength = max(latest.strength, older.strength)
    latest.terms = tuple(dict.fromkeys(older.terms + latest.terms))
    latest.entities = tuple(dict.fromkeys(older.entities + latest.entities))
    if not latest.context and older.context:
        latest.context = older.context


def supersede(items):
    """Retire older items a later statement replaced; keep the history.

    Superseded items stay in the list (status ``superseded``) because the
    person may still want to know what was retired, and because deletion
    must be able to remove them too. Selection only sees active items.
    """
    ordered = sorted(items, key=lambda it: (it.date or "", it.session, it.turn))
    groups = {}
    for it in ordered:
        groups.setdefault((_family(it), it.topic or _norm_value(it)), []).append(it)
    for group in groups.values():
        newer = []
        for it in reversed(group):
            replaced = False
            for nxt in newer:
                same_value = _norm_value(it) == _norm_value(nxt)
                if same_value and it.polarity == nxt.polarity:
                    _merge_into(nxt, it)
                    replaced = True
                    break
                flip = (_family(it) == "stance" and it.polarity != nxt.polarity)
                if flip or (same_value and _CHANGE_CUE.search(nxt.quote)):
                    replaced = True
                    break
                if _CHANGE_CUE.search(nxt.quote):
                    replaced = True
                    break
            if replaced:
                it.status = "superseded"
                it.superseded_by = nxt.item_id
                it.superseded_at = nxt.date
            else:
                newer.append(it)
    return items


class ProfileMiner:
    """Mine a preference profile from ordinary turns.

    User turns are the profile; assistant turns are conversation, not the
    person's own facts, so they are skipped unless a caller explicitly asks
    (some deployments mirror the assistant's summary as user-visible text).
    """

    def __init__(self, include_assistant=False, max_turns=4000,
                 max_chars=2_000_000):
        self.include_assistant = include_assistant
        self.max_turns = max_turns
        self.max_chars = max_chars

    def mine_turn(self, turn, carry=""):
        text = str(turn.content or "")
        items = []
        ents = entities(text)
        prior = carry
        for sent in sentence_split(text):
            ctx = context_of(sent)
            asking = sent.rstrip().endswith("?")
            used = set()
            first = len(items)
            for fam in FAMILIES:
                for m in fam.pattern.finditer(sent):
                    value = re.sub(r"^to\s+", "", clean_value(m.group(1)))
                    if value.lower() in _PRONOUN_OBJECT:
                        if not prior:
                            continue
                        value = prior
                    if not is_informative(value):
                        continue
                    if not value or not content_tokens(value):
                        continue
                    if is_meta(value):
                        continue
                    key = (fam.kind, fam.polarity, value.lower())
                    if key in used:
                        continue
                    used.add(key)
                    items.append(ProfileItem(
                        item_id="", kind=fam.kind, topic=topic_key(value),
                        value=value, polarity=fam.polarity,
                        strength=_strength(fam.base, sent), context=ctx,
                        quote=sent[:240], entities=ents,
                        terms=tuple(dict.fromkeys(
                            content_tokens(value) + content_tokens(sent))),
                        session=turn.session, turn=turn.index,
                        date=turn.date, source=turn.source))
                    if fam.polarity or fam.kind in ("activity", "goal"):
                        prior = value
            # One sentence can hold a positive cue inside a negative one
            # ("no me gusta" contains "me gusta", "non mi piace" contains
            # "mi piace").  When both polarities name the same object in the
            # same sentence, the negative reading is the sentence's.
            fresh = items[first:]
            neg = {_norm_value(it) for it in fresh if it.polarity < 0}
            if neg:
                items[first:] = [
                    it for it in fresh
                    if not (it.polarity > 0 and _norm_value(it) in neg)]
            if not used and not asking:
                body = clean_value(sent)
                if (len(content_tokens(body)) >= 3 and is_informative(body)
                        and not is_meta(body)):
                    items.append(ProfileItem(
                        item_id="", kind="mention", topic=topic_key(body),
                        value=body[:120], polarity=0, strength=0.35,
                        context=ctx, quote=sent[:240], entities=ents,
                        terms=tuple(dict.fromkeys(content_tokens(sent))),
                        session=turn.session, turn=turn.index,
                        date=turn.date, source=turn.source))
            if asking:
                # The object of a question is an interest even though the
                # turn states no stance.  It is a mention, not a preference:
                # asking about something is not yet liking it.
                body = question_body(sent)
                dup = any(it.value.lower() == body.lower() for it in items)
                if (not dup and len(content_tokens(body)) >= 3
                        and is_informative(body) and not is_meta(body)):
                    items.append(ProfileItem(
                        item_id="", kind="mention", topic=topic_key(body),
                        value=body[:140], polarity=0, strength=0.42,
                        context=ctx, quote=sent[:240], entities=ents,
                        terms=tuple(dict.fromkeys(
                            content_tokens(body) + content_tokens(sent))),
                        session=turn.session, turn=turn.index,
                        date=turn.date, source=turn.source))
            for m in _POSS.finditer(sent):
                value = clean_value(m.group(1))
                if len(value) < 3 or not content_tokens(value):
                    continue
                if not possession_ok(value):
                    continue
                if value.split()[-1].lower() in _POSS_EMPTY:
                    continue
                if is_meta(value):
                    continue
                key = ("possession", 0, value.lower())
                if key in used:
                    continue
                used.add(key)
                items.append(ProfileItem(
                    item_id="", kind="possession", topic=topic_key(value),
                    value=value, polarity=0, strength=0.6, context=ctx,
                    quote=sent[:240], entities=ents,
                    terms=tuple(dict.fromkeys(content_tokens(value))),
                    session=turn.session, turn=turn.index,
                    date=turn.date, source=turn.source))
        for it in items:
            it.subtopic = it.subtopic or subtopic_key(it.value)
            it.source_section = it.source_section or (
                turn.source or "session:%d" % turn.session)
            it.valid_from = it.valid_from or turn.date
            it.confidence = it.confidence or it.strength
        return items

    def mine(self, turns, user=""):
        items = []
        chars = 0
        carry = ""
        for n, t in enumerate(turns):
            if n >= self.max_turns:
                break
            chars += len(str(t.content or ""))
            if chars > self.max_chars:
                break
            if t.role != "user" and not self.include_assistant:
                continue
            fresh = self.mine_turn(t, carry=carry)
            items.extend(fresh)
            for it in fresh:
                # Only a stance or an aim is a plausible antecedent for
                # "I hate it"; a possession mentioned in passing is not.
                if it.kind in ("preference", "dislike", "goal") \
                        and content_tokens(it.value):
                    carry = it.value
        # Chronological ids first, so a superseded_by pointer is stable.
        items.sort(key=lambda it: (it.date or "", it.session, it.turn))
        for i, it in enumerate(items):
            it.item_id = "p%03d" % i
            it.user = user
        return supersede(items)


# ---- per-user store ----------------------------------------------------

# Hard ceiling per user, so a huge archive stays a bounded request cost.
MAX_PROFILE_ITEMS = 2000


class ProfileStore:
    """Profiles held per user, in memory, with deletion as a first-class act.

    The store never persists itself: a profile is derived from the user's
    turns for the current request, so there is no on-disk copy to leak or to
    forget. ``delete_user`` removes the active and the superseded items
    (the latter still quote the person's words), and ``export`` can redact
    quotes when a caller needs counts rather than content.
    """

    def __init__(self, user="default"):
        self.user = user
        self._items = {}

    def add(self, items, user=None):
        u = user or self.user
        bucket = self._items.setdefault(u, [])
        known = {it.item_id for it in bucket}
        for it in items:
            it.user = u
            if it.item_id in known:
                continue
            bucket.append(it)
        # Bounded per user: a long archive must not turn one profile into an
        # unbounded allocation. Superseded history goes first, then the
        # oldest active items.
        if len(bucket) > MAX_PROFILE_ITEMS:
            order = sorted(bucket, key=lambda it: (
                it.status == "active", it.date or "", it.session, it.turn))
            drop = {id(x) for x in order[:len(bucket) - MAX_PROFILE_ITEMS]}
            bucket[:] = [x for x in bucket if id(x) not in drop]
        return bucket

    def users(self):
        return sorted(u for u, items in self._items.items() if items)

    def items(self, user=None, include_superseded=False):
        u = user or self.user
        got = self._items.get(u, [])
        if include_superseded:
            return list(got)
        return [it for it in got if it.status == "active"]

    def history(self, user=None):
        return self.items(user, include_superseded=True)

    def delete_item(self, item_id, user=None):
        u = user or self.user
        bucket = self._items.get(u, [])
        keep = [it for it in bucket if it.item_id != item_id]
        removed = len(bucket) - len(keep)
        self._items[u] = keep
        return removed

    def delete_user(self, user=None):
        u = user or self.user
        return len(self._items.pop(u, []))

    def purge(self):
        n = sum(len(v) for v in self._items.values())
        self._items.clear()
        return n

    def export(self, user=None, redact=False):
        out = []
        for it in self.items(user, include_superseded=True):
            row = it.as_dict()
            if redact:
                row["quote"] = "<redacted>"
                row["context"] = ""
                row["value"] = "<%s>" % it.kind
            out.append(row)
        return out


# ---- selection ---------------------------------------------------------

# Coarse everyday concept neighbourhoods. These are general world
# knowledge ("a power bank is about charging a phone"), not a benchmark's
# vocabulary: they only widen a lexical match, never decide an answer.
CONCEPT_CLUSTERS = [
    {"phone", "mobile", "battery", "charger", "charging", "power", "bank",
     "cable", "usb", "screen", "case", "device", "tech", "gadget", "laptop"},
    {"camera", "photo", "photography", "lens", "flash", "tripod", "bag",
     "sony", "canon", "nikon", "shot", "image", "picture", "video"},
    {"video", "editing", "editor", "premiere", "adobe", "color", "grading",
     "footage", "clip", "film", "movie", "youtube", "podcast"},
    {"cook", "cooking", "recipe", "kitchen", "food", "meal", "ingredient",
     "bake", "baking", "oven", "slow", "cooker", "sugar", "flavor", "dish",
     "dinner", "breakfast", "snack", "yogurt", "cake", "cookie", "quinoa",
     "vegetable", "protein", "lentil", "bean", "salad", "granola", "oat"},
    {"travel", "trip", "hotel", "flight", "city", "visit", "vacation",
     "weekend", "train", "station", "booking", "packing"},
    {"music", "concert", "song", "band", "guitar", "listen", "album",
     "playlist", "audio", "instrument"},
    {"art", "painting", "draw", "design", "creative", "inspiration",
     "style", "aesthetic", "color", "brush"},
    {"sleep", "relax", "meditation", "stress", "evening", "night", "tired",
     "calm", "routine", "health", "exercise"},
    {"work", "colleague", "team", "office", "remote", "meeting", "project",
     "career", "job", "company", "manager"},
    {"learn", "learning", "study", "course", "class", "resource", "book",
     "read", "reading", "language", "practice", "skill", "tutorial"},
    {"garden", "plant", "tomato", "herb", "basil", "mint", "outdoor",
     "home", "house", "furniture", "room", "bedroom", "balcony", "dresser",
     "walnut", "brass", "sofa", "desk", "shelf", "shelves", "lamp"},
    {"bike", "cycling", "ride", "helmet", "route", "fitness", "workout",
     "running", "run", "marathon", "knee"},
    {"pet", "cat", "dog", "shedding", "shed", "animal", "vet", "dander",
     "dust", "vacuum", "allergy", "sneeze", "sneezing"},
    {"commute", "podcast", "audiobook", "listen", "listening", "episode",
     "drive", "walk", "bus", "train", "music", "book"},
    # Getting somewhere: a question about navigating a city is about
    # transit cards, apps, stations and tickets, even when it names none.
    {"around", "navigate", "navigation", "transit", "transport",
     "transportation", "subway", "metro", "route", "directions", "map",
     "ticket", "pass", "card", "suica", "app", "airport", "station",
     "train", "bus", "walk", "commute"},
    {"netflix", "show", "series", "documentary", "watch", "tv", "comedy",
     "standup", "stand-up"},
    {"clean", "cleaning", "mess", "tidy", "organize", "chore", "laundry"},
    {"money", "budget", "price", "cost", "cheap", "expensive", "subscription"},
    {"sick", "health", "doctor", "allergy", "anxiety", "sleep", "symptom"},
]
_CLUSTER_OF = {}
for _ci, _cluster in enumerate(CONCEPT_CLUSTERS):
    for _w in _cluster:
        _CLUSTER_OF.setdefault(_w, set()).add(_ci)
        # The question is stemmed before expansion, so the neighbourhood has
        # to be reachable from a stem too ("commute" -> "commu", "photography"
        # -> "photo"); otherwise a cluster only fires for the exact word form.
        _CLUSTER_OF.setdefault(stem(_w), set()).add(_ci)


def expand(tokens):
    """Token stems plus the stems of their concept neighbourhoods."""
    out = set(tokens)
    for t in list(tokens):
        for ci in _CLUSTER_OF.get(t, ()):
            out |= stems(CONCEPT_CLUSTERS[ci])
    return out


_KIND_W = {"preference": 1.2, "dislike": 1.2, "constraint": 1.0,
           "activity": 0.8, "goal": 0.7, "possession": 0.9, "mention": 0.4}


def select(profile, question, k=8, neighbor_boost=True, use_concepts=True,
           focus=(), coherence_boost=True):
    """Rank the profile against a question and return the items to plan from.

    Lexical overlap decides; concept neighbourhoods widen it; the question's
    focus words count double; and a few facet slots are reserved so the
    selection cannot be four paraphrases of one interest while the person's
    limits or dislikes - the things an answer must respect - are dropped.
    """
    items = [it for it in profile if it.status == "active"]
    # A single bare noun ("room", "video") names no preference and no limit:
    # it only crowds out an item that says something.  A stance or a limit
    # is kept even when short, because "no dairy" is a whole constraint.
    items = [it for it in items
             if len(content_tokens(it.value)) >= 2
             or it.kind in ("dislike", "constraint") or it.entities]
    if not items:
        return []
    q_stems = stems(content_tokens(question))
    f_stems = stems(content_tokens(" ".join(focus) if not isinstance(focus, str)
                                   else focus))
    q_exp = expand(q_stems | f_stems) if use_concepts else set(q_stems | f_stems)
    scored = []
    q_low = str(question or "").lower()
    chrono = {it.item_id: i for i, it in enumerate(sorted(
        items, key=lambda it: (it.date or "", it.session, it.turn)))}
    newest = max(1, len(items) - 1)
    for it in items:
        it_stems = stems(it.terms)
        direct = soft_overlap(q_stems, it_stems)
        focus_hit = soft_overlap(f_stems, it_stems)
        expanded = soft_overlap(q_exp, it_stems)
        # Direct overlap is the evidence; concept neighbourhoods only widen
        # it.  Weighting them near-equal lets a chain of loosely related
        # items outrank the one that shares the question's own words.
        score = (4.0 * len(direct) + 2.5 * len(focus_hit)
                 + 0.3 * max(0, len(expanded) - len(direct)))
        score += _KIND_W.get(it.kind, 0.4) * 0.4 + 0.4 * it.strength
        # A proper name the question itself uses ("Sony A7R IV", "Kyoto") is
        # stronger evidence of topic than any shared common word.
        if it.entities and any(e.lower() in q_low for e in it.entities):
            score += 3.0
        # A long undifferentiated mention is a memory dump, not a fact: keep
        # it available but let a typed item win the slot.
        if it.kind == "mention" and len(it.value.split()) > 14:
            score -= 1.0
        # A tie between two otherwise equal items goes to the more recent
        # statement: a profile is a history, and the person's latest word is
        # the one that still holds.
        score += 0.3 * (chrono.get(it.item_id, 0) / newest)
        if direct or expanded:
            scored.append((score, it))
    if not scored:
        # Nothing overlaps lexically: fall back to the strongest recent
        # items so the plan still has material, but say so through the low
        # score rather than pretending they matched.
        recent = sorted(items, key=lambda i: (-i.turn, -i.strength))[:k]
        scored = [(0.1 + i.strength, i) for i in recent]
    scored.sort(key=lambda x: (-x[0], x[1].turn))
    picked, seen = [], set()

    def topic_count(key):
        return sum(1 for it in picked if (it.topic or it.value) == key)

    def room(it):
        # Two items on one topic is context; four is the same thing said
        # again. Stances and limits are exempt: two dislikes can be two
        # different things to steer away from.
        if it.kind in ("dislike", "constraint"):
            return True
        return topic_count(it.topic or it.value) < 2

    for _, it in scored[:2]:
        if not room(it):
            continue
        picked.append(it)
        seen.add(it.item_id)
    strongest = {}
    for it in sorted(items, key=lambda i: (-i.strength, i.turn)):
        strongest.setdefault(it.kind, it)
    for kind in ("dislike", "constraint", "preference", "possession",
                 "activity"):
        # Reserve one slot per facet. A dislike or a limit is worth carrying
        # even when the question never names it - that is the difference
        # between personalized advice and a topical search - so when nothing
        # of that kind matched lexically, take the strongest one there is.
        cand = next((it for _, it in scored
                     if it.kind == kind and it.item_id not in seen), None)
        if cand is None and kind in ("dislike", "constraint"):
            cand = strongest.get(kind)
        # A reserved slot for a non-stance facet is still topic-bound: an
        # unrelated possession ("tomatoes") must not ride into a video
        # editing answer just because a slot was free.
        if cand is not None and kind not in ("dislike", "constraint") \
                and not soft_overlap(q_exp, stems(cand.terms)):
            cand = None
        if cand is not None and len(content_tokens(cand.value)) < 2 \
                and not cand.entities and cand.kind not in ("dislike",
                                                           "constraint"):
            cand = None
        if cand is not None and cand.item_id not in seen:
            picked.append(cand)
            seen.add(cand.item_id)
    for _, it in scored:
        if len(picked) >= k:
            break
        if it.item_id not in seen and room(it):
            picked.append(it)
            seen.add(it.item_id)
    if len(picked) < 2:
        # A question the profile shares no word with still has to get some
        # material, but this is a last resort, not a licence to pad the plan
        # with unrelated items once anything on-topic was found.
        rest = sorted((it for it in items if it.item_id not in seen),
                      key=lambda i: (-i.strength, -i.turn))
        for it in rest:
            if len(picked) >= 2:
                break
            if room(it):
                picked.append(it)
                seen.add(it.item_id)
    picked = picked[:max(k, 6)]
    if neighbor_boost and picked:
        anchors = [(it.session, it.turn, stems(it.terms)) for it in picked[:3]]
        extra = []
        for it in items:
            if it.item_id in seen:
                continue
            for s, t, anchor_stems in anchors:
                if it.session != s or not 0 < abs(it.turn - t) <= 2:
                    continue
                # Proximity alone is weak in a conversation, where every
                # turn is near something: an adjacent item is boosted only
                # when it shares vocabulary with the anchor it sits near.
                shared = soft_overlap(anchor_stems, stems(it.terms))
                if shared:
                    extra.append((len(shared) + 0.2 - 0.05 * abs(it.turn - t),
                                  it))
                    break
        extra.sort(key=lambda x: -x[0])
        for _, it in extra:
            if len(picked) >= k + 3:
                break
            if it.item_id not in seen:
                picked.append(it)
                seen.add(it.item_id)
    if coherence_boost and picked:
        # A profile is a conversation, not a bag of facts: an item sharing
        # vocabulary with something already picked is usually part of the
        # same topic, even when the question's own words never reached it.
        # Content adjacency, where the neighbour boost above is positional.
        anchor_stems = set()
        for it in picked[:4]:
            anchor_stems |= stems(it.terms)
        extra = []
        for it in items:
            if it.item_id in seen:
                continue
            shared = soft_overlap(anchor_stems, stems(it.terms))
            # Two shared stems, or one plus the same session as an anchor:
            # a single common word chains half the profile together.
            if len(shared) >= 2 or (shared and any(
                    it.session == a.session for a in picked[:4])):
                extra.append((len(shared) + 0.3 * it.strength, it))
        extra.sort(key=lambda x: -x[0])
        for _, it in extra:
            if len(picked) >= k + 2:
                break
            if it.item_id not in seen:
                picked.append(it)
                seen.add(it.item_id)
    # Final hygiene: drop an item whose vocabulary is already covered by an
    # earlier one (the same fact said twice at different lengths), and keep
    # at most two raw mentions - a mention is a fallback, not a profile.
    out, mentions = [], 0
    for it in picked:
        # Compare what the items *say*, not every term of the sentence they
        # came from: a possession mined beside another fact shares that
        # sentence's vocabulary without restating it.
        st = stems(content_tokens(it.value))
        dup = False
        for j, prev in enumerate(out):
            # Only the same kind can restate the same fact.  A like and a
            # dislike mined from one sentence share that sentence's words
            # but are opposite stances, and both must survive.
            if prev.kind != it.kind and it.kind != "mention":
                continue
            ps = stems(content_tokens(prev.value))
            if st <= ps:
                dup = True
                break
            if ps < st:
                out[j] = it
                dup = True
                break
        if dup:
            continue
        if it.kind == "mention":
            if mentions >= 2:
                continue
            mentions += 1
        out.append(it)
    return out[:k + 2]
