"""The sentence read once: every reader's spans, deduplicated."""
import re

from core_py.extraction_bind_parts.readers_value import _READERS


def _span_candidates(text):
    """Every typed span as ``(kind, value, start, end, score)``, reader order."""
    cands = []
    for reader in _READERS:
        try:
            cands.extend(reader(text))
        except (re.error, ValueError):
            continue
    return cands


def typed_candidates(text):
    """The sentence's spans as typed candidate dicts for the binder."""
    out = []
    for span in _span_candidates(text):
        k, v, s, e, sc = span[:5]
        if v in (None, "", [], {}):
            continue
        cand = {"kind": k, "value": v, "start": int(s), "end": int(e),
                "score": float(sc)}
        if len(span) > 5 and span[5]:
            if isinstance(span[5], dict):
                cand.update(span[5])
            else:
                cand["key"] = span[5]
        out.append(cand)
    # the same value twice from one reader ("four" and "four people") is
    # one reading: keep the longer span, which carries more of the sentence.
    kept = []
    for cand in sorted(out, key=lambda c: (-(c["end"] - c["start"]),
                                          c["start"])):
        if any(k["kind"] == cand["kind"] and k["value"] == cand["value"]
               and k["start"] <= cand["start"] and cand["end"] <= k["end"]
               for k in kept):
            continue
        kept.append(cand)
    return sorted(kept, key=lambda c: (c["start"], c["end"]))
