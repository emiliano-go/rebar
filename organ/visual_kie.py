"""The value beside a field label the question quotes (key information extraction)."""
import re
from typing import Sequence

from organ.visual_core import OcrLine, _content_tokens, _trim_span


def _quoted_label_value_answer(rows: Sequence[OcrLine], question: str):
    """The value beside a field label quoted in the question.

    Key-information-extraction questions name the label verbatim ("what is
    the value for 'NAME OF ACCOUNT'?"); the value is the remainder of that
    row or the row immediately under it.  Matching is token-based so a
    punctuation difference or a missed trailing word does not lose the row.
    """
    m = re.search(r"['\"\u2018\u2019\u201c\u201d]([^'\"\u2018\u2019\u201c\u201d]{2,120})"
                  r"['\"\u2018\u2019\u201c\u201d]", question or "")
    if not m:
        return None
    label = _trim_span(m.group(1)).rstrip(":").strip()
    label_toks = [t for t in _content_tokens(label) if len(t) >= 2]
    if not label_toks:
        return None
    best = None
    best_score = 0
    for i, row in enumerate(rows):
        rtoks = set(_content_tokens(row.text))
        hits = sum(1 for t in label_toks if t in rtoks)
        if not hits:
            continue
        # Prefer the row covering the most label words, then the tightest row.
        score = hits * 10 - abs(len(rtoks) - len(label_toks))
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    row_text = rows[best].text
    # Remove the label phrase from the row, case-insensitively, and keep the
    # remainder as the value.  If the row is only the label, read the row
    # below it.
    rest = re.sub(re.escape(label), " ", row_text, flags=re.I)
    rest = _trim_span(re.sub(r"^[\s:;,.\-]+|[\s:;,.\-]+$", "", rest))
    if (len(rest) >= 2 and re.search(r"[A-Za-z0-9]", rest)
            and rest.lower() != label.lower()
            and not set(_content_tokens(rest)) <= set(label_toks)):
        return rest, best
    for j in range(best + 1, min(best + 3, len(rows))):
        nxt = _trim_span(rows[j].text)
        if len(nxt) >= 2 and re.search(r"[A-Za-z0-9]", nxt):
            return nxt, j
    return None
