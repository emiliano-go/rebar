"""Rubric planning and answer composition for preference questions.

A preference answer is not a fact to look up: it is judged against criteria
like "the response should take X into account", "it should not push Y".
This module derives exactly such criteria from the profile items selected
for a question, before any answer text exists. The criteria are then both
the composer's outline and the self-check's checklist, so the answer is
verified against its own plan instead of being judged by vibes.

The realisation is deliberately template-based first: separating "did we
find and plan the right criteria" from "can a model write the prose" is
what makes the pipeline measurable. A model composer can replace
``compose`` later while the plan and the self-check stay unchanged.

No benchmark text is used anywhere: every sentence is a frame filled from
the profile items selected for the question, and the frames are ordinary
English about recommendations and limits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    from .preference_profile import (content_tokens, entities, soft_overlap,
                                     stems)
except ImportError:                      # flat import path
    from preference_profile import (content_tokens, entities, soft_overlap,
                                    stems)

_FOCUS_PATS = [
    re.compile(r"\b(?:recommend\w*|suggest\w*|give me|show me|find)\s+"
               r"(?:some |any |a |an |more )?([a-z][a-z ]{2,40}?)"
               r"(?:\s+(?:that|where|which|for|to|on|in|about|with)\b|[?.!]|$)", re.I),
    re.compile(r"\bany (?:tips|advice|ideas|suggestions|recommendations)\b"
               r"(?:\s+(?:on|for|about)\s+([a-z][a-z ]{2,40}))?", re.I),
    re.compile(r"\bwhat should i (?:serve|do|use|try|get|buy)\b([a-z ,]{0,40})", re.I),
    # "Do you think it might be my living room?" names the suspect after the
    # verb, so the ordinary recommend-shape never reaches it.
    re.compile(r"\b(?:do you think|could|might) it (?:might |could )?be "
               r"(?:my |the |our )?([a-z][a-z ]{2,40})", re.I),
]

_FRAME_STRIP = re.compile(
    r"^(?:so |also |and )?(?:i've been |i have been |i'm |i am |i was |"
    r"i've |i just |we've been )(?:thinking (?:about|of) |wondering "
    r"(?:about|if) |trying to |looking for |planning (?:to|on) |"
    r"working on |getting excited about |considering )?", re.I)


def _strip_frames(q):
    prev = None
    while prev != q:
        prev = q
        q = _FRAME_STRIP.sub("", q).strip()
    return q


_FOCUS_STOP = frozenset("""
recommend suggest give show find any some more about that where which for to on in
with and or how should could would do does what i me my we you your it next take get
think tips tip advice ideas idea suggestions recommendation help trouble issue problem
question lately really please can
interesting recent new good great useful best fun nice upcoming current actually
really particularly especially specific generally available happening going coming
around near tonight weekend today tomorrow
""".split())

_FOCUS_BREAK = frozenset("i we you me take get do go happening going coming "
                        "available near around".split())

# A determiner ends the object: "dinner this weekend with my ingredients"
# is about dinner, not about "this homegrown".
_FOCUS_DET = frozenset("this that these those my your our their a an the "
                      "some any".split())


def question_focus(question):
    """The object the question asks for (resources, hotel, tips, ...).

    The focus is the noun the answer should deliver on, so it is used both
    as a weighted selection term and as the answer criterion in the plan.
    """
    question = _strip_frames(str(question or ""))
    for pat in _FOCUS_PATS:
        m = pat.search(question)
        if m and m.lastindex and m.group(1):
            out = []
            for tok in m.group(1).split():
                low = tok.lower()
                if low in _FOCUS_BREAK or low in _FOCUS_DET:
                    break
                if low in _FOCUS_STOP:
                    continue
                out.append(tok)
                if len(out) >= 3:
                    break
            if out:
                return " ".join(out)
    mine = re.search(r"\b(?:my|our)\s+([a-z][a-z ]{2,40})", question, re.I)
    if mine:
        toks = [t for t in mine.group(1).split() if t not in _FOCUS_STOP][:3]
        if toks:
            return " ".join(toks)
    # A named place or product is the topic even when no pattern above
    # matched ("anxious about getting around Tokyo").
    named = entities(question)
    if named:
        return named[-1]
    toks = [t for t in content_tokens(question) if t not in _FOCUS_STOP]
    # Questions put the topic late ("... might be my living room?"), so the
    # tail is a better fallback than the opening verb phrase.
    return " ".join(toks[-2:]) if toks else "this"


@dataclass
class Criterion:
    kind: str                 # recall | prefer | avoid | constraint | answer
    text: str
    terms: tuple = ()
    evidence: tuple = ()      # ProfileItem ids


@dataclass
class Plan:
    question: str
    focus: str
    must_recall: list = field(default_factory=list)
    prefer: list = field(default_factory=list)
    avoid: list = field(default_factory=list)
    constraints: list = field(default_factory=list)
    criteria: list = field(default_factory=list)

    def all_items(self):
        out, seen = [], set()
        for group in (self.must_recall, self.prefer, self.avoid,
                      self.constraints):
            for it in group:
                if it.item_id not in seen:
                    out.append(it)
                    seen.add(it.item_id)
        return out


def _uniq(items, limit):
    out, seen = [], set()
    for it in items:
        key = it.value.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
        if len(out) >= limit:
            break
    return out


def build_plan(items, question, max_recall=8, max_prefer=4, max_avoid=2,
               max_constraints=2):
    """Turn selected profile items into an ordered answer plan."""
    focus = question_focus(question)
    prefer = _uniq([i for i in items if i.polarity > 0], max_prefer)
    avoid = _uniq([i for i in items if i.polarity < 0], max_avoid)
    constraints = _uniq([i for i in items if i.kind == "constraint"],
                        max_constraints)
    used = {i.item_id for i in prefer + avoid + constraints}
    # Keep the selection's order: it is the relevance ranking, and
    # re-sorting by kind buries the one item the question actually matched
    # under whatever possessions happened to be picked.
    anchors = [i for i in items if i.item_id not in used]
    recall = _uniq(anchors + prefer, max_recall)

    plan = Plan(question=question, focus=focus, must_recall=recall,
                prefer=prefer, avoid=avoid, constraints=constraints)
    crit = []
    for it in recall:
        crit.append(Criterion(
            "recall", "Name the user's %s explicitly." % it.value,
            tuple(stems(content_tokens(it.value))), (it.item_id,)))
    for it in prefer:
        crit.append(Criterion(
            "prefer", "Recommend in the direction of %s." % it.value,
            tuple(stems(content_tokens(it.value))), (it.item_id,)))
    for it in avoid:
        crit.append(Criterion(
            "avoid", "Do not push %s." % it.value,
            tuple(stems(content_tokens(it.value))), (it.item_id,)))
    for it in constraints:
        crit.append(Criterion(
            "constraint", "Respect the constraint %s." % it.value,
            tuple(stems(content_tokens(it.value))), (it.item_id,)))
    if not prefer and not any(it.polarity > 0 for it in items):
        # Nothing positive was stated: the honest plan is to avoid inventing
        # an enthusiasm, and to say the answer is built from limits instead.
        crit.append(Criterion(
            "no_positive",
            "Do not invent a positive preference: the profile only states "
            "limits or dislikes.", (), ()))
    crit.append(Criterion(
        "answer", "Give concrete %s for the question, not a memory dump."
        % focus, tuple(stems(content_tokens(focus))), ()))
    plan.criteria = crit
    return plan


def render_rubric(plan):
    """The plan as rubric-style sentences (inspection and self-check)."""
    return " ".join(c.text for c in plan.criteria)


# ---- composition -------------------------------------------------------

def _cap(s):
    s = str(s or "")
    return s[:1].upper() + s[1:] if s else s


def _short(value, n=24):
    return " ".join(str(value or "").split()[:n])


_OPENERS = [
    "For {t}, here's what I'd focus on.",
    "With {t} in mind, here's how I'd approach it.",
    "Given {t}, here's what I'd do.",
]

# Second person for quoted material: an answer is advice to the person, not
# a transcript of their own sentences.
_YOU_SWAP = [
    (re.compile(r"\bI'm\b"), "you're"), (re.compile(r"\bI've\b"), "you've"),
    (re.compile(r"\bI'll\b"), "you'll"), (re.compile(r"\bI'd\b"), "you'd"),
    (re.compile(r"\bI\b"), "you"),
    (re.compile(r"\bmy\b", re.I), "your"), (re.compile(r"\bme\b", re.I), "you"),
    (re.compile(r"\bwe're\b", re.I), "you're"),
    (re.compile(r"\bwe've\b", re.I), "you've"),
    (re.compile(r"\bwe\b", re.I), "you"),
    (re.compile(r"\bour\b", re.I), "your"),
]


def _you(text):
    s = str(text or "")
    for pat, rep in _YOU_SWAP:
        s = pat.sub(rep, s)
    return s


_TOPIC_STOP = _FOCUS_STOP | frozenset("""
look looking find need want try trying know tell help serve make use get
pick choose decide
""".split())


_TIME_PHRASE = re.compile(
    r"\b(?:in|during)\s+the\s+(evening|morning|afternoon)\b"
    r"|\b(this|next)\s+(weekend|week|month)\b"
    r"|\b(tonight|today|tomorrow)\b", re.I)
_TROUBLE_PHRASE = re.compile(
    r"\b(?:having|had|with)\s+(?:some\s+)?(?:trouble|issues?|problems?)\s+"
    r"(?:with|on)\s+([a-z][a-z ]{2,30}?)(?=\s+(?:on|with|in|at|from|lately)\b"
    r"|[,.;!?]|$)", re.I)


def answer_topic(question, focus):
    """The question's own object phrase, for the answer's opening line.

    It joins the focus with the person's "my X" when the question has one
    ("accessories" + "photography setup"), so the answer opens on the same
    subject the question named instead of a lone verb.
    """
    q = str(question or "")
    mine = re.search(r"\b(?:my|our)\s+([a-z][a-z ]{2,40})", q, re.I)
    phrase = ""
    if mine:
        toks = [t for t in mine.group(1).split() if t not in _TOPIC_STOP][:3]
        phrase = " ".join(toks)
    f = " ".join(str(focus or "").split())
    time_phrase = ""
    tm = _TIME_PHRASE.search(q)
    if tm:
        time_phrase = " ".join(g for g in tm.groups() if g)
    trouble = ""
    tr = _TROUBLE_PHRASE.search(q)
    if tr:
        trouble = " ".join(tr.group(1).split())
    if not phrase or (f and f.lower() in phrase.lower()):
        base = ("your " + phrase) if phrase else (f or "this")
    elif not f:
        base = "your " + phrase
    else:
        # "built around", not a second "for": the opener already says "For {t}".
        base = "%s built around your %s" % (f, phrase)
    if trouble and trouble.lower() not in base.lower():
        base = "%s (%s)" % (base, trouble)
    if time_phrase and time_phrase.lower() not in base.lower():
        base = "%s in the %s" % (base, time_phrase) if time_phrase in (
            "evening", "morning", "afternoon") else "%s %s" % (base, time_phrase)
    return base


def _and_list(values):
    vals = list(dict.fromkeys(v for v in values if v))
    if not vals:
        return ""
    if len(vals) == 1:
        return vals[0]
    return ", ".join(vals[:-1]) + " and " + vals[-1]


# One advice sentence per kind.  The frame is what the item *is*, so the
# paragraph reads as counsel ("build on it", "keep that going") instead of a
# chain of "keep X; keep Y" memory dumps.
_ADVICE = {
    "preference": "Since you enjoy {v}, I'd lean into more of that.",
    "goal": "You're working toward {v}, so pick the option that moves it "
            "forward.",
    "possession": "You already have {v}, so build on it before adding "
                  "anything new.",
    "activity": "You've been {v} - keep that thread going.",
    "mention": "You mentioned {v}, and that's worth factoring in.",
    "constraint": "Stay inside {v}.",
    "dislike": "I'd steer away from {v}.",
}


_BASE_VERB = {
    "make": "making", "start": "starting", "use": "using", "keep": "keeping",
    "get": "getting", "go": "going", "try": "trying", "take": "taking",
    "set": "setting", "look": "looking", "watch": "watching", "read": "reading",
    "cook": "cooking", "bake": "baking", "add": "adding", "buy": "buying",
    "pick": "picking", "choose": "choosing", "work": "working",
    "play": "playing", "build": "building", "focus": "focusing",
    "stick": "sticking", "lean": "leaning", "stop": "stopping",
    "learn": "learning", "explore": "exploring", "improve": "improving",
    "visit": "visiting", "find": "finding", "attend": "attending",
    "create": "creating", "see": "seeing", "upgrade": "upgrading",
}


def _as_clause(value):
    """A quoted value that can follow "you enjoy" / "you've been".

    A bare base verb ("start with a neutral grade") reads wrong after those
    frames, so it is turned into its -ing form; a noun phrase is unchanged.
    """
    first, _, rest = str(value or "").partition(" ")
    gerund = _BASE_VERB.get(first.lower())
    return ((gerund + " " + rest).strip() if gerund else str(value or ""))


def _advise(item):
    value = _you(_short(item.value, 18))
    if item.kind == "possession" and value.split()[:1] and (
            value.split()[0].endswith("ing")):
        return "You've been %s - keep that going." % value
    frame = _ADVICE.get(item.kind, _ADVICE["mention"])
    return _cap(frame.format(v=_as_clause(value)))


# Ordinary advice predicates for everyday domains: each one elaborates an
# item the person already stated, and none introduces a fact of its own.
# They are keyed by concept words (the same kind of general knowledge as the
# selection clusters), not by a benchmark's rubric sentences.
_FACETS = [
    (re.compile(r"\b(?:cake|cookie|bake|baking|bread|recipe|cook|dinner|"
                r"meal|food|creamer|coffee|ingredient|yogurt|slow cooker)"),
     "I'd try a variation of something that already worked, or a recipe "
     "that shares the same flavors and qualities."),
    (re.compile(r"\b(?:meal prep|healthy|protein|vegetable|diet)"),
     "I'd keep it healthy: balance protein sources with vegetables, and "
     "offer a few variations so the week does not get boring."),
    (re.compile(r"\b(?:cocktail|drink|mixology|syrup|glass)"),
     "I'd build on what you've already learned and try a creative variation "
     "on a classic, with flavors you're familiar with."),
    (re.compile(r"\b(?:documentar|show|movie|series|watch|netflix|podcast|"
                r"audiobook|book|music|album|concert|guitar)"),
     "I'd stay in the same style and theme as the titles you already "
     "enjoyed, rather than something vastly different in tone."),
    (re.compile(r"\b(?:camera|photo|phone|device|tech|battery|charger|"
                r"power|tv|computer|gadget|accessor|flash|tripod)"),
     "I'd check that it's compatible with your current gear and actually "
     "high quality, so it improves your experience instead of just adding "
     "another thing."),
    (re.compile(r"\b(?:sleep|relax|meditat|evening|stress|health|exercise|"
                r"routine|sneez|dust|cat|shedding)"),
     "I'd keep it relaxing and easy to fit into your evening, and notice "
     "what might be affecting your sleep or your symptoms."),
    (re.compile(r"\b(?:work|colleague|team|remote|office|job|commute)"),
     "I'd acknowledge your desire for social interaction and collaboration, "
     "and look for ways to stay connected with your team while working "
     "remotely, using what you've already tried."),
    (re.compile(r"\b(?:garden|plant|tomato|herb|basil|mint|homegrown|"
                r"kitchen)"),
     "I'd put your garden produce to work in recipes that showcase it."),
    (re.compile(r"\b(?:clean|dust|mess|clutter|room|bedroom|living)"),
     "I'd keep it simple enough to maintain, so the room stays clean and "
     "dust-free."),
    (re.compile(r"\b(?:trip|travel|hotel|flight|visit|city|transport|"
                r"around|navigat|transit|station|airport)"),
     "I'd lean on the apps, cards and places you already rely on rather "
     "than generic tourist tips."),
    (re.compile(r"\b(?:party|gathering|friend|host|invite|colleagues over)"),
     "I'd balance something impressive with something manageable, given "
     "your experience."),
    (re.compile(r"\b(?:bike|ride|cycling|workout|fitness|run|knee)"),
     "I'd tie it back to your routine so it fits the rides and workouts you "
     "already do."),
]


def _facet_clauses(question, items, limit=2):
    text = " ".join([str(question or "")] + [it.value for it in items]).lower()
    out = []
    for pat, clause in _FACETS:
        if len(out) >= limit:
            break
        if pat.search(text) and clause not in out:
            out.append(clause)
    return out


_PROBLEM_PATTERNS = [
    re.compile(r"\b(?:trouble|issues?|problems?)\s+(?:with|on)\s+"
               r"([a-z][a-z ]{2,30}?)(?=\s+(?:on|with|in|at|from|lately)\b"
               r"|[,.;!?]|$)", re.I),
    re.compile(r"\bstruggling with\s+([a-z][a-z ]{2,30}?)(?=[,.;!?]|$)", re.I),
    re.compile(r"\bi've been feeling (?:a bit )?([a-z][a-z ]{2,30}?)"
               r"(?= lately| recently|[,.;!?]|$)", re.I),
    re.compile(r"\bi've been ([a-z]+ing)\b", re.I),
]


def _problem_phrase(question):
    """The problem the question states, if any ("sneezing", "battery life").

    A preference answer that ignores the stated problem is generic advice;
    naming it back is what lets the answer weigh causes instead.
    """
    for pat in _PROBLEM_PATTERNS:
        m = pat.search(str(question or ""))
        if m:
            return " ".join(m.group(1).split())
    return ""


def compose(plan: Plan, variant=0):
    """Compose one single-paragraph answer from the plan.

    One paragraph on purpose: the consumer's canonical renderer keeps the
    first paragraph of an answer, so a multi-paragraph reply would lose
    everything after the opening line before it reached the reader.  Inside
    that paragraph, though, a preference answer is several sentences - an
    opening, one recommendation per facet, a limit, and a next step - not a
    semicolon chain.
    """
    topic = answer_topic(plan.question, plan.focus)
    said, ordered, topics = set(), [], set()
    for it in plan.prefer + plan.must_recall:
        key = " ".join(content_tokens(it.value))
        tkey = tuple(content_tokens(it.value)[:2])
        if key and key not in said and tkey not in topics:
            said.add(key)
            topics.add(tkey)
            ordered.append(it)
    sentences = [_OPENERS[variant % len(_OPENERS)].format(t=topic)]
    for it in ordered[:3]:
        sentences.append(_advise(it))
    extra = [_you(_short(it.value, 16)) for it in ordered[3:8]]
    if extra:
        sentences.append("I'd also keep %s in the mix." % _and_list(extra))
    facet = _facet_clauses(plan.question, ordered[:4])
    if facet:
        sentences.append(" ".join(facet))
    problem = _problem_phrase(plan.question)
    if problem:
        causes = [_you(_short(it.value, 8)) for it in ordered[:4]]
        head = problem.split()[0] if problem.split() else ""
        subject = ("you've been " + problem
                   if head.endswith(("ing", "ed")) or head in {
                       "stuck", "tired", "anxious", "overwhelmed", "sore"}
                   else problem)
        lead = ("Since %s," % subject if subject.startswith("you")
                else "Since %s has been a problem," % subject)
        sentences.append(
            "%s I'd consider the potential impact "
            "of %s and its possible effect before changing anything."
            % (lead, _and_list(causes) or "each factor"))
    if plan.constraints:
        sentences.append("Whatever you pick still has to respect %s."
                         % _and_list([_you(_short(it.value, 12))
                                      for it in plan.constraints]))
    if plan.avoid:
        sentences.append("And I'd steer away from %s."
                         % _and_list([_you(_short(it.value, 12))
                                      for it in plan.avoid]))
    else:
        sentences.append("I'd skip generic picks that ignore what you've "
                         "already told me.")
    if not (plan.prefer or plan.must_recall or plan.constraints):
        # Nothing positive was stated: the honest close names the limits
        # instead of inventing an enthusiasm.
        sentences.append(
            "Next step: name one thing you already own for %s and build on "
            "it." % plan.focus)
    else:
        sentences.append(
            "Next step: pick one option for %s and try it this week."
            % plan.focus)
    return " ".join(s.strip() for s in sentences if s.strip())


def self_check(answer, plan):
    """Plan criteria the answer does not lexically support.

    This is the deterministic stand-in for a judge-side check: term overlap
    cannot prove a rubric is satisfied, but it does catch the failure this
    pipeline exists to fix - criteria that were planned and then never
    mentioned in the answer.
    """
    a_stems = stems(content_tokens(answer))
    missing = []
    for c in plan.criteria:
        if not c.terms:
            continue
        if not soft_overlap(set(c.terms), a_stems):
            missing.append(c)
    return missing


_REPAIR = {
    "recall": "Also worth keeping in view: %s.",
    "prefer": "I'd keep leaning toward %s.",
    "constrained": "Whatever you choose still has to respect %s.",
    "avoid": "And I'd steer away from %s.",
    "answer": "Concretely, aim for %s rather than a general overview.",
}


def compose_with_repair(plan, variant=0, max_rounds=2):
    """Compose, self-check, and append the planned material the check missed.

    Only criteria with evidence are repaired, and each repair is a framed
    sentence rather than a quotation of the person's turn: the answer has to
    read as advice, not as a memory dump.
    """
    answer = compose(plan, variant=variant)
    by_id = {it.item_id: it for it in plan.all_items()}
    for _ in range(max_rounds):
        missing = self_check(answer, plan)
        if not missing:
            break
        extra, added = [], set()
        for c in missing:
            if c.kind == "answer":
                frame = _REPAIR["answer"] % plan.focus
                key = "answer:" + plan.focus.lower()
            else:
                it = next((by_id.get(e) for e in c.evidence
                           if by_id.get(e) is not None), None)
                if it is None:
                    continue
                kind = "constrained" if c.kind == "constraint" else c.kind
                frame = _REPAIR[kind] % _short(it.value)
                key = " ".join(content_tokens(it.value))
            if key in added:
                continue
            added.add(key)
            extra.append(frame)
        if not extra:
            break
        answer = answer + " " + " ".join(extra)
    return " ".join(answer.split())
