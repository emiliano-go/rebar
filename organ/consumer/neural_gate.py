"""Gate for answer-changing neural arms: fire, abstain, or fall back to rules.

The neural stack (CQ rerank, pointer-copy realization, multiview, candidate
selection, step control) is allowed to change an answer, and a change is only
worth keeping when something at inference time supports it. The gate is that
decision, made after the stack produced its answer and before it is returned:

``agree`` (the default)
    Keep a change only when its normalized value is the base answer's
    (surface repair: casing, a template wrapper, a unit word), or when the
    base was an abstention and the proposed value is entity-like and
    grounded in the archive. A semantically different value is discarded.

``grounded``
    Also keep a differing value when every content word of it appears in the
    cited span text and it is entity-like.

``off``
    No gating: the stack's answer is returned unchanged.

The measured reason for ``agree`` as the default: on the paired LoCoMo slice
(304 questions) the stack produced 0 wins and 4 losses against the rules, and
every loss was a template wrapper ("According to the evidence, the answer is
X.") around the correct value - the wrapper alone turned EM 1 into 0 and made
the fused-answer policy refuse a correct count. A gate that only accepts
agreement is provably zero-loss for the cases the rules already answer.
"""
import os
import re

MODES = ("off", "agree", "grounded")
ENV = "REBAR_NEURAL_GATE"
try:
    from ..policy_config import value as _policy_value
except ImportError:  # flat import path (script/test)
    from policy_config import value as _policy_value

_WRAP = re.compile(
    r"^\s*(?:according to|based on|looking at)\s+(?:the\s+)?evidence,?\s*"
    r"(?:the\s+answer\s+is|we\s+can\s+(?:see|say)\s+that|it\s+is)\s*",
    re.I)
_TAIL = re.compile(r"\s*[.]?\s*$")


def mode():
    default = str(
        _policy_value("neural_gate", "mode_default", "off")).strip().lower()
    raw = str(os.environ.get(ENV) or default).strip().lower()
    return raw if raw in MODES else "off"


def enabled():
    return mode() != "off"


def strip_realization(text):
    """The answer slot of a templated realization, or the text unchanged.

    The pointer-copy head was trained on "According to the evidence, the
    answer is {ans}."; the wrapper is the head's template, not part of the
    answer, and the downstream verifier reads the value, not the sentence.
    """
    s = str(text or "").strip()
    m = _WRAP.match(s)
    if m:
        s = s[m.end():]
    s = _TAIL.sub("", s).strip()
    return s or str(text or "").strip()


def normalize(text):
    """Case, articles, punctuation and whitespace folded for agreement."""
    s = str(text or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def _entity_like(text):
    s = str(text or "").strip()
    if not s or len(s) > 80 or len(s.split()) > 8:
        return False
    if not re.match(r"^[A-Z0-9]", s):
        return False
    return not re.search(r"[!?]", s)


def _grounded(value, span_text):
    words = [w for w in normalize(value).split() if len(w) > 2]
    if not words or not span_text:
        return False
    hay = normalize(span_text)
    return all(w in hay for w in words)


def decide(base, proposed, span_text="", base_abstained=False):
    """(keep_proposed, reason) for one answer change.

    ``base`` and ``proposed`` are answer strings; ``base_abstained`` says the
    rules produced no answer at all (an empty string is also read as one).
    No model, no lookup: only the two values and the cited text.
    """
    prop = strip_realization(proposed)
    b = str(base or "").strip()
    if not prop:
        # an empty proposal is not a surface repair: it would erase a real
        # answer, so it is accepted only when there was nothing to erase
        return (not b), "empty proposal"
    if normalize(prop) == normalize(b):
        return True, "agreement"
    if mode() == "off":
        return True, "gate off"
    abstained = base_abstained or not b
    if abstained and _entity_like(prop) and _grounded(prop, span_text):
        return True, "grounded fill of an abstention"
    if mode() == "grounded" and _entity_like(prop) \
            and _grounded(prop, span_text):
        return True, "grounded replacement"
    return False, "disagrees with the rules answer"
