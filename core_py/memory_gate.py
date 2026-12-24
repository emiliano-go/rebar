"""MemoryGate: when a refused personal-history turn may read the archive.

A person's own history lives in two places: the record stores (a structured
subset) and the document archive (everything they said or handed over). A
record store that holds nothing about the subject is not the same as a
question with no answer - the archive may still hold the evidence - so a
refused record turn hands off to the docs lane instead of ending in a false
abstention.

This module owns only the DECISION, never the answer: whether the turn is a
personal-history question, whether it plainly names the store it was routed
to, and whether what the docs lane returned is an answer at all.

No benchmark vocabulary lives here. The rules are about first-person
questions, recall cues and answer shape, so any archive of a person's own
material is served by the same code.
"""
import re

from core_py.shared import _question_shape

# A question about the owner speaks about them: "I", "my", "we", "our" ...
# The apostrophe forms are spelled out because \b treats "i'm" as two words.
_FIRST_PERSON = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|we|we're|we've|our|us)\b",
    re.IGNORECASE)

# Interrogative leads that are not wh-words: "do I ...", "can you ...",
# "would it ...". _question_shape only knows wh-words and a trailing "?".
_AUX_LEAD = re.compile(
    r"^\s*(?:can|could|would|should|do|does|did|is|are|was|were|have|has|"
    r"had|will|am|any)\b", re.IGNORECASE)

# A turn that asks the assistant to recall an earlier exchange is a history
# question even when it is phrased as a statement ("I was going through our
# previous chat ...").
_RECALL_CUE = re.compile(
    r"\b(?:remind me|previous (?:chat|conversation|exchange|discussion)|"
    r"last (?:chat|conversation|time)|looking back|going (?:back|through)|"
    r"follow(?:ing)? up on|you (?:told|said|mentioned|recommended|suggested|"
    r"gave|created|wrote|made)|we (?:discussed|talked|chatted|covered)|"
    r"earlier you|our last|back to our)\b", re.IGNORECASE)

# Asking for advice about the owner's own life is the same kind of turn:
# there is no record store for "how do I keep my kitchen clean", and the
# archive holds what they already said about it.
_ADVICE_CUE = re.compile(
    r"\b(?:any (?:tips|ideas|suggestions|advice|recommendations)|"
    r"suggest|recommend|what should i|how can i|how do i|help me)\b",
    re.IGNORECASE)


# A bare "show/list my X" is a read of the store, not a question about a
# life. "show me what I bought" keeps its question: the object after the
# verb is a clause, not a possessive store.
_STORE_READ = re.compile(
    r"^\s*(?:show|list|display|print|open|read)\s+(?:me\s+)?(?:my|our|the)\b",
    re.IGNORECASE)

# A shared conversation is about its participants, and a question names them
# in the third person ("What did Caroline research?"). A proper name in the
# grammatical SUBJECT slot - after an auxiliary, or as a possessive - is the
# third-person form of "I": it asks about a person the archive can hold. A
# name in an object position ("the capital of France") is the world's
# business, not the archive's, so it stays a plain routing question.
_SUBJECT_NAME = re.compile(
    r"\b(?:did|does|do|has|have|had|is|was|were|would|could|can|will|"
    r"should|might|must)\s+([A-Z][a-z]+)\b")
_POSSESSIVE_NAME = re.compile(r"\b([A-Z][a-z]+)'s\b")


def _named_subject(text):
    """True when a proper name fills the subject slot of the turn."""
    return bool(_SUBJECT_NAME.search(text) or _POSSESSIVE_NAME.search(text))


def personal_history(text):
    """True when the turn is a question about the owner's own history.

    First person is required: a turn about the world is the archive's
    business only through ordinary routing. Among first-person turns, the
    ones that ask something - a question shape, a recall cue, or a request
    for advice - are history questions. An imperative ("add milk to my
    list") is a command to a store, not a question about a life, and is
    deliberately excluded.
    """
    raw = str(text or "")
    low = " ".join(raw.lower().split())
    if not low:
        return False
    if _STORE_READ.match(low):
        return False
    if not (_FIRST_PERSON.search(low) or _named_subject(raw)):
        return False
    if _question_shape(low) or _AUX_LEAD.match(low) or low.endswith("?"):
        return True
    if _RECALL_CUE.search(low) or _ADVICE_CUE.search(low):
        return True
    return False


# The attribute a possessive question asks about ("my last name before I
# changed it" -> "last name"). A relative/temporal clause after the phrase
# talks about the change, not the attribute, so matching stops there.
_ATTR_CLAUSE = re.compile(
    r"\b(?:before|after|when|whenever|since|until|till|while|once|if|"
    r"because|although|though|that|which|who|whom|whose|where|why|how|"
    r"i|i'm|i've|i'd|i'll|we|we're|we've|you|he|she|they|it)\b",
    re.IGNORECASE)
_ATTR_STOP = frozenset({
    "a", "an", "the", "my", "our", "your", "their", "its", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "was", "were", "is", "are", "be", "been", "do",
    "does", "did", "have", "has", "had", "can", "could", "would", "should",
    "will", "shall", "may", "might", "must", "at", "in", "on", "of", "to",
    "for", "from", "by", "with", "about", "and", "or", "so", "please",
    "still", "now", "ever", "just", "also", "too", "not", "no",
})
# Words that name an aspect of a subject rather than the subject itself:
# "my office number" is about the office, "my sister's name" about the sister.
_ASPECT_WORDS = frozenset({
    "name", "number", "code", "address", "phone", "email", "date", "url",
    "id", "status", "price", "cost", "colour", "color", "size", "password",
    "pin", "title", "model", "brand", "version", "amount", "total", "count",
})


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 1 and w not in _ATTR_STOP]


def attribute_tokens(text):
    """Content words naming the attribute a possessive question asks about."""
    m = re.search(r"\b(?:my|our)\s+(.+)$", str(text or "").strip(),
                  re.IGNORECASE)
    if not m:
        return []
    phrase = re.split(r"[?.!,;]", m.group(1), maxsplit=1)[0]
    phrase = _ATTR_CLAUSE.split(phrase, maxsplit=1)[0]
    return _words(phrase)


def title_match_score(text, title):
    """How specifically a fact record's title names the asked attribute.

    Every content word of the title has to be named in the question's
    possessive attribute phrase ("last name" matches "last name"; "credit
    history" does not). Matching whole words, and requiring the title to be
    covered rather than merely sharing one token, keeps a substring like
    "it" inside "credit" or a neighbour topic ("office wifi" for "my office")
    from answering a different question. The title also has to contain the
    phrase's subject head, so "my office kitchen" never falls back to the
    bare "office" record; aspect words ("number", "name") are not the head.
    The number of matched title words ranks a compound title above its bare
    head ("office wifi" over "office").
    """
    asked_words = attribute_tokens(text)
    if not asked_words:
        return 0
    asked = set(asked_words)
    title_words = set(_words(title))
    if not title_words or not title_words <= asked:
        return 0
    content = [w for w in asked_words if w not in _ASPECT_WORDS] \
        or asked_words
    if content[-1] not in title_words:
        return 0
    return len(title_words)


def title_matches(text, title):
    """True when a fact record's title names the asked attribute."""
    return title_match_score(text, title) > 0


# A past or change frame asks for a value the store may have overwritten but
# the archive still remembers ("what was my name before I changed it"). The
# frame has to belong to a possessive attribute question: "How old was I" and
# "an old colleague" mention age or a noun description, not a replaced value.
_HISTORY_LEAD = re.compile(
    r"^\s*(?:what|which)\s+(?:was|were)\s+(?:my|our)\b", re.IGNORECASE)
_HISTORY_CHANGE = re.compile(
    r"\b(?:before|previously|formerly|used\s+to|changed|"
    r"change(?:d)?\s+(?:it|my|from|to))\b", re.IGNORECASE)


def history_question(text):
    """True when the turn asks for an earlier or replaced value."""
    raw = str(text or "")
    if not attribute_tokens(raw):
        return False
    return bool(_HISTORY_LEAD.match(raw) or _HISTORY_CHANGE.search(raw))


def archive_query(text):
    """The question with the change clause removed, for the archive reader.

    "What was my last name before I changed it?" asks about the attribute
    "last name" at an earlier point. The change clause describes the event
    that replaced it, not the attribute, and leaving it in the retrieval
    query lets the event's words outrank the value. The past tense in "was"
    already tells the archive reader to prefer the earlier statement.
    """
    raw = str(text or "").strip()
    if not history_question(raw) or not attribute_tokens(raw):
        return raw
    m = re.search(
        r"\s+(?:before|after|once|since|until|till|when)\b.*$",
        raw, re.IGNORECASE)
    if not m:
        return raw
    head = raw[:m.start()].rstrip(" ,;:")
    if head and _question_shape(head.lower()):
        return head
    return raw


def names_store(text, spec):
    """True when the turn names the record store itself.

    "what is on my shopping list" is a question about the store, and when the
    store holds nothing the honest answer is the store's own refusal - the
    archive must not be searched for a different subject. Only the tool's own
    vocabulary counts: strong keywords and multiword phrases are the names a
    person uses for that store, while an ordinary word that happens to be a
    keyword ("spend") is weak evidence and does not block the handoff.
    """
    low = " ".join(str(text or "").lower().split())
    if not low or not isinstance(spec, dict):
        return False
    names = [str(spec.get("name") or "")]
    names += list(spec.get("strong_keywords") or [])
    names += [k for k in (spec.get("keywords") or []) if " " in str(k)]
    for name in names:
        name = str(name).strip().lower()
        if name and re.search(r"\b%s\b" % re.escape(name), low):
            return True
    return False


_HEADING = re.compile(r"^\s*#{1,6}\s")
_TURN_HEADING = re.compile(r"\n#{1,6}\s+\d+\s+(?:User|Assistant|System|Tool)\b")


def acceptable_answer(got):
    """True when the docs lane returned a grounded answer, not a refusal.

    A refusal carries no evidence, and a bare archive heading is a window of
    the transcript rather than an answer to the question: both are rejected,
    so the record turn's own named refusal stays the honest end of the turn.
    """
    if not isinstance(got, dict) or got.get("status") != "done":
        return False
    value = got.get("value")
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip()
    if _HEADING.match(text) or _TURN_HEADING.search(text):
        return False
    if re.fullmatch(
            r"(?:i|you|he|she|it|we|they|this|that|these|those|there|here)"
            r"(?:'s|'re|'ve|'d|'ll|'m)?[.!?]*",
            text.lower()):
        return False
    return True
