"""Enum candidates: declared members, described choices, ordinal picks."""
import difflib
import re
from typing import Any, Sequence

from organ.value_completion_parts.common import Candidate, _words


#: Scale words that name the same end of a common axis.  Kept tiny and
#: general: a temperature scale is the only domain-specific pair.
_ENUM_HINTS = {
    "celsius": {"metric", "centigrade"},
    "fahrenheit": {"imperial", "us", "customary"},
    "kelvin": {"standard", "scientific", "absolute"},
    "metric": {"celsius"},
    "imperial": {"fahrenheit"},
}
_HIGH_WORDS = {"highest", "high", "maximum", "max", "most", "greatest",
               "largest", "top", "last", "critical"}
_LOW_WORDS = {"lowest", "low", "minimum", "min", "least", "mildest",
              "smallest", "bottom", "first", "trivial"}


def _ordinal_enum_candidates(text: str, choices: Sequence[Any]) -> list[Candidate]:
    """Map 'the most severe level' onto the end of an ordered enum."""
    values = [c for c in choices if isinstance(c, str)]
    if len(values) < 2 or len(values) != len(choices):
        return []
    words = set(_words(text))
    position = None
    if words & _LOW_WORDS:
        position = 0
    elif words & _HIGH_WORDS:
        position = -1
    if position is None:
        return []
    for m in re.finditer(r"\b(?:second|third|fourth)\s+"
                         r"(?:highest|most|lowest|least)\b", text, re.I):
        step = {"second": 1, "third": 2, "fourth": 3}[
            m.group(0).split()[0].lower()]
        position = (-1 - step) if re.search(r"highest|most", m.group(0),
                                            re.I) else step
    choice = values[position]
    return [Candidate(value=choice, mode="enum", span=None, surface=choice,
                      score=0.7, meta={"choice": choice,
                                       "ordinal": position})]
# ---------------------------------------------------------------------------


# enums
# ---------------------------------------------------------------------------

def _enum_mentions(text: str, choices: Sequence[Any],
                   cues: dict[str, set[str]] | None = None) -> list[Candidate]:
    low = text.lower()
    out: list[Candidate] = []
    for choice in choices:
        surface = str(choice)
        word = surface.lower().strip()
        if not word:
            continue
        best: tuple[float, tuple[int, int], str] = (0.0, (0, 0), "")
        exact = re.search(r"\b%s\b" % re.escape(word), low)
        if exact:
            # a longer choice that matches is more specific: "Electropop"
            # beats the "Pop" inside it.
            best = (1.0 + len(word) / 1000.0,
                    (exact.start(), exact.end()), text[exact.start():exact.end()])
            exact_hit = True
        else:
            exact_hit = False
            # any inflection: "running" for "run"
            stem = word.rstrip("s") if word.endswith("s") else word
            m = re.search(r"\b%s\w*" % re.escape(stem), low) if len(stem) > 2 \
                else None
            if m:
                best = (0.75, (m.start(), m.end()), text[m.start():m.end()])
            else:
                tokens = set(_words(word))
                for m in re.finditer(r"[^.;!?]{1,80}", text):
                    window = set(_words(m.group(0)))
                    if tokens and tokens <= window:
                        score = 0.55 + 0.05 * len(tokens)
                        if score > best[0]:
                            best = (score, (m.start(), m.end()),
                                    m.group(0).strip())
                        break
                if not best[0]:
                    ratio = difflib.SequenceMatcher(None, word, low).ratio()
                    if ratio >= 0.72:
                        best = (0.5 * ratio, (0, len(text)), text)
        cue = (cues or {}).get(word) or set()
        cue = set(cue) | _ENUM_HINTS.get(word, set())
        if cue and cue & set(_words(text)):
            best = (best[0] + 0.25, best[1], best[2] or word)
        if best[0] > 0:
            out.append(Candidate(value=choice, mode="enum", span=best[1],
                                 surface=best[2], score=best[0],
                                 meta={"choice": surface, "exact": exact_hit}))
    out.sort(key=lambda c: -c.score)
    return out
