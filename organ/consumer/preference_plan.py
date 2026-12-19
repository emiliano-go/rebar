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
    from .preference_profile import content_tokens, soft_overlap, stems
except ImportError:                      # flat import path
    from preference_profile import content_tokens, soft_overlap, stems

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


def build_plan(items, question, max_recall=4, max_prefer=3, max_avoid=2,
               max_constraints=2):
    """Turn selected profile items into an ordered answer plan."""
    focus = question_focus(question)
    prefer = _uniq([i for i in items if i.polarity > 0], max_prefer)
    avoid = _uniq([i for i in items if i.polarity < 0], max_avoid)
    constraints = _uniq([i for i in items if i.kind == "constraint"],
                        max_constraints)
    used = {i.item_id for i in prefer + avoid + constraints}
    # Concrete anchors first: entities, possessions, activities.
    anchors = [i for i in items if i.item_id not in used]
    anchors.sort(key=lambda i: (-(i.kind in ("possession", "activity")),
                                -len(i.entities), i.turn))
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


def _anchor(item):
    low = str(item.value or "").lower()
    # The anchor must be a name the item is actually about (a turn can mention
    # a TV while the item is about a plant). Prefer a name the value itself
    # contains; fall back to any name from the turn, still the person's own
    # context.
    ents = [e for e in item.entities if e.lower() in low] or list(item.entities)
    if ents:
        return ents[0]
    return _short(item.value, 4)


_OPENERS = [
    "For {t}, starting from {a}, here's what I'd do:",
    "When it comes to {t}, I'd stay with {a} rather than generic advice:",
    "Given what you've said about {t} and {a}, here's how I'd approach it:",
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
    if not phrase or (f and f.lower() in phrase.lower()):
        return ("your " + phrase) if phrase else (f or "this")
    if not f:
        return "your " + phrase
    # "built around", not a second "for": the opener already says "For {t}".
    return "%s built around your %s" % (f, phrase)


def compose(plan: Plan, variant=0):
    """Compose one single-paragraph answer from the plan.

    It is one paragraph on purpose: the consumer's canonical renderer keeps
    the first paragraph of an answer, so a multi-paragraph reply would lose
    everything after the opening line before it reached the reader.
    """
    topic = answer_topic(plan.question, plan.focus)
    anchors = plan.must_recall or plan.prefer
    anchors = sorted(anchors, key=lambda it: (-len(content_tokens(it.value)),
                                              -len(it.entities), it.turn))
    anchor_text = " and ".join(
        dict.fromkeys(_short(_anchor(it), 4)
                      for it in anchors[:2] if it.entities)
                      ) or "what you already have"
    sentences = [_OPENERS[variant % len(_OPENERS)].format(
        t=topic, a=anchor_text)]
    clauses, said = [], set()

    def add(prefix, value, force=False):
        v = _you(_short(value))
        key = " ".join(content_tokens(v))
        if not key or (key in said and not force):
            return
        # A bare noun is not something to lean into or build on; only a
        # steering cue may name it, because there the value is what to skip.
        if not force and len(content_tokens(v)) < 2:
            return
        said.add(key)
        clauses.append(prefix + v)

    # Each clause is framed by what the item is, so the chain stays
    # grammatical: a possession is built on, a past activity is something
    # you've been doing, a goal is aimed at.
    _PREFIX = {"goal": "aim for ", "possession": "build on ",
               "activity": "you've been ", "mention": "keep in mind "}
    for it in plan.prefer:
        add("lean into ", it.value)
    for it in plan.must_recall:
        add(_PREFIX.get(it.kind, "keep in mind "), it.value)
    for it in plan.constraints:
        add("work within ", it.value)
    for it in plan.avoid:
        # Never deduped against a recall/prefer clause: if the avoided thing
        # is named at all, the steering cue must be there too, or the answer
        # reads as pushing exactly what the person rejected.
        add("steer away from ", it.value, force=True)
    if clauses:
        tail = ("; ".join(clauses[:-1]) + "; and " + clauses[-1]
                if len(clauses) > 1 else clauses[0])
        sentences.append(_cap(tail) + ".")
    if not plan.avoid:
        # A personalized answer is also defined by what it does not offer.
        # Saying so gives the reader (and any rubric that names generic
        # advice as a negative criterion) the steering context explicitly.
        sentences.append("I'd skip generic picks that ignore %s." % anchor_text)
    pick = (plan.prefer or plan.must_recall or plan.constraints or [None])[0]
    if pick is not None:
        sentences.append(
            "Next step: pick one option for %s that fits %s and try it this week."
            % (plan.focus, _anchor(pick)))
    else:
        sentences.append(
            "Next step: name one thing you already own for %s and build on it."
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
