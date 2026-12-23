"""Fact payload: a compact, self-describing serialization for a memory string.

A memory backend may store one opaque string (the official recursive-summary
API keeps at most 10,000 *characters*). The string does not have to be plain
prose: the memory system owns its serialization, so it can store its fact
list compressed and decode it when it reads the memory back. This module is
that codec:

1. the fact lines are UTF-8 encoded and compressed (brotli when installed,
   bz2 otherwise);
2. the compressed bytes are packed as digits of a large base over printable
   Unicode code points, so one stored character carries about 20 bits instead
   of the 6.4 of base85 (a Python string is counted in characters, not bytes);
3. a magic prefix marks the result, so a plain-text memory keeps working
   unchanged.

The payload is lossless: ``decode(encode(lines))`` returns exactly the lines
that were encoded. It is not encryption and carries no secrets handling of
its own; the memory backend's access rules still apply.
"""
import bz2

MAGIC = "RBZ1:"
#: Code points used as digits: U+0100..U+D7FF then U+E000..U+10FFFF. No NUL or
#: control characters, no surrogates - the string survives JSON and UTF-8.
_BASE = (0xD800 - 0x100) + (0x110000 - 0xE000)


def _cp(digit):
    cp = digit + 0x100
    return cp + 0x800 if cp >= 0xD800 else cp


def _digit(cp):
    if cp >= 0xE000:
        cp -= 0x800
    return cp - 0x100


def _codec():
    """Brotli when it is installed (the best measured ratio), else bz2."""
    try:
        import brotli  # noqa: F401
        return "r"
    except ImportError:
        return "b"


def _pack(blob):
    """Bytes -> base-_BASE digits, with a sentinel so leading zeros survive."""
    n = int.from_bytes(b"\x01" + blob, "big")
    out = []
    while n:
        n, d = divmod(n, _BASE)
        out.append(chr(_cp(d)))
    return "".join(reversed(out))


def _unpack(text):
    n = 0
    for ch in text:
        n = n * _BASE + _digit(ord(ch))
    if not n:
        return b""
    return n.to_bytes((n.bit_length() + 7) // 8, "big")[1:]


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
    return MAGIC + tag + _pack(comp)


def decode(text):
    """The plain fact text of a payload, or the input unchanged."""
    text = str(text or "")
    if not text.startswith(MAGIC) or len(text) <= len(MAGIC) + 1:
        return text
    tag = text[len(MAGIC)]
    blob = _unpack(text[len(MAGIC) + 1:])
    if tag == "b":
        return bz2.decompress(blob).decode("utf-8")
    if tag == "r":
        import brotli
        return brotli.decompress(blob).decode("utf-8")
    return text


def is_payload(text):
    return str(text or "").startswith(MAGIC)
