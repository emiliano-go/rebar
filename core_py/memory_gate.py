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
    return True
