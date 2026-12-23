"""Fact payload: a compact, self-describing serialization for a memory string.

A memory backend may store one opaque string (the official recursive-summary
API keeps at most 10,000 characters). The string does not have to be plain
prose: the memory system owns its serialization, so it can store its fact
list compressed and decode it when it reads the memory back. This module is
that codec - bz2 over UTF-8 text, base85 for a text-safe string, with a magic
prefix so a plain-text memory keeps working unchanged.

The payload is lossless: ``decode(encode(lines))`` returns exactly the lines
that were encoded. It is not encryption and carries no secrets handling of
its own; the memory backend's access rules still apply.
"""
import base64
import bz2

MAGIC = "RBZ1:"


def _codec():
    """Brotli when it is installed (the best measured ratio), else bz2."""
    try:
        import brotli  # noqa: F401
        return "r"
    except ImportError:
        return "b"


def encode(lines, cap=None):
    """Serialize lines to one payload string, optionally bounded by cap.

    ``lines`` must already be in priority order (most valuable first): when a
    cap is given, the longest prefix whose payload fits is kept, so the
    caller's ranking decides what survives, not this codec.
    """
    lines = [str(line) for line in lines]
    if cap is None:
        return _encode(lines)
    lo, hi, best = 0, len(lines), MAGIC
    while lo <= hi:
        mid = (lo + hi) // 2
        payload = _encode(lines[:mid])
        if len(payload) <= cap:
            best, lo = payload, mid + 1
        else:
            hi = mid - 1
    return best


def _encode(lines):
    raw = "\n".join(lines).encode("utf-8")
    tag = _codec()
    if tag == "r":
        import brotli
        comp = brotli.compress(raw, quality=11)
    else:
        comp = bz2.compress(raw, 9)
    return MAGIC + tag + base64.b85encode(comp).decode("ascii")


def decode(text):
    """The plain fact text of a payload, or the input unchanged."""
    text = str(text or "")
    if not text.startswith(MAGIC) or len(text) <= len(MAGIC):
        return text
    blob = base64.b85decode(text[len(MAGIC) + 1:].encode("ascii"))
    tag = text[len(MAGIC)]
    if tag == "b":
        return bz2.decompress(blob).decode("utf-8")
    if tag == "r":
        import brotli
        return brotli.decompress(blob).decode("utf-8")
    return text


def is_payload(text):
    return str(text or "").startswith(MAGIC)
