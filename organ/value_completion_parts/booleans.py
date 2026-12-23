"""Boolean candidates: truth words, negation scope, field mentions."""
import re

from organ.value_completion_parts.common import Candidate, _field_words


# ---------------------------------------------------------------------------
# booleans
# ---------------------------------------------------------------------------

_TRUE_WORDS = {"yes", "true", "enable", "enabled", "include", "included",
               "with", "on", "allow", "allowed", "require", "required",
               "must", "always", "confirm", "confirmed", "accept",
               "activate", "active", "use", "keep", "should"}
_FALSE_WORDS = {"no", "false", "disable", "disabled", "exclude",
                "excluded", "without", "off", "deny", "denied", "never",
                "reject", "rejected", "deactivate", "inactive", "skip",
                "omit", "ignore", "shouldn't", "cannot", "can't", "don't",
                "doesn't", "isn't", "aren't", "won't", "not"}
_NEGATORS = {"not", "never", "no", "without", "don't", "doesn't", "isn't",
             "aren't", "won't", "cannot", "can't", "shouldn't", "n't"}


_NEGATIVE_PHRASES = (
    r"\bleave\s+(?:it\s+)?out\b", r"\bskip\b", r"\bomit\b", r"\bexclude\b",
    r"\bwithout\b", r"\bno\s+need\s+to\b", r"\bdo\s+not\b", r"\bdon'?t\b",
    r"\bnever\b", r"\bnot\s+(?:required|needed|include|allowed)\b",
    r"\bif\s+false\b", r"\bfor\s+false\b", r"\bavoid\b", r"\bdisable\b",
    r"\bturn\s+off\b", r"\bswitch\s+off\b",
)
_POSITIVE_PHRASES = (
    r"\bdo\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bgo\s+ahead\s+and\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bplease\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bif\s+true\b", r"\bfor\s+true\b", r"\benable\b", r"\bturn\s+on\b",
    r"\bswitch\s+on\b", r"\bmake\s+sure\b", r"\bensure\b",
)


def _bool_mentions(text: str) -> list[Candidate]:
    tokens = list(re.finditer(r"[A-Za-z']+", text))
    out: list[Candidate] = []
    for i, token in enumerate(tokens):
        word = token.group(0).lower()
        polarity = True if word in _TRUE_WORDS else (
            False if word in _FALSE_WORDS else None)
        if polarity is None:
            continue
        # negation scope: "do not include", "not required", "never allow"
        window = [t.group(0).lower() for t in tokens[max(0, i - 5):i]]
        negated = any(w in _NEGATORS for w in window)
        if negated:
            polarity = not polarity
        span = (token.start(), token.end())
        if negated and i:
            span = (tokens[max(0, i - 5)].start(), token.end())
        strength = 1.0 if word in {"yes", "no", "true", "false", "with",
                                  "without", "enabled", "disabled"} else 0.8
        out.append(Candidate(value=polarity, mode="boolean", span=span,
                             surface=text[span[0]:span[1]], score=strength,
                             meta={"word": word, "negated": negated}))
    for pattern, value in (
            [(p, False) for p in _NEGATIVE_PHRASES]
            + [(p, True) for p in _POSITIVE_PHRASES]):
        for m in re.finditer(pattern, text, re.I):
            out.append(Candidate(value=value, mode="boolean",
                                 span=(m.start(), m.end()),
                                 surface=m.group(0), score=1.0,
                                 meta={"phrase": m.group(0).lower()}))
    return out


def _field_bool_candidates(text: str, field: str) -> list[Candidate]:
    """A boolean argument named in the request is true unless it is negated."""
    out: list[Candidate] = []
    for word in _field_words(field):
        if len(word) < 4:
            continue
        for m in re.finditer(r"\b%s\w*" % re.escape(word), text, re.I):
            window = text[max(0, m.start() - 45):m.end() + 45]
            negated = any(re.search(p, window, re.I)
                          for p in _NEGATIVE_PHRASES)
            out.append(Candidate(
                value=not negated, mode="boolean",
                span=(m.start(), m.end()), surface=m.group(0),
                score=0.65, meta={"field_word": word, "negated": negated}))
    return out
