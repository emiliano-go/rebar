"""When a chat turn asks for LaTeX, and what it asks to have typeset.

Only a turn that both names LaTeX and brings something to typeset is ours: an attached file or
picture, or source text in the message. A question about LaTeX is left to the rest of the loop.
"""
from __future__ import annotations

import base64
import os
import re
import tempfile

from .organ import _looks_like_source

_ASKS = re.compile(r"\b(latex|typeset)\b|\.tex\b", re.I)
_EXT = {"png": ".png", "jpeg": ".jpg", "jpg": ".jpg", "webp": ".webp", "tiff": ".tiff", "bmp": ".bmp"}
_DATA = re.compile(r"data:image/(\w+);base64,(.+)", re.S)


def asks(text: str) -> bool:
    return bool(_ASKS.search(text or ""))


def body(text: str) -> str | None:
    """The source in the message, without the line that asks for it; None when there is none."""
    if "\\documentclass" in text:
        return text[text.index("\\documentclass"):]
    head, sep, rest = text.partition("\n")
    if sep and _ASKS.search(head):
        text = rest.strip("\n")
    elif ":" in head and _ASKS.search(head.split(":", 1)[0]):
        text = (head.split(":", 1)[1] + sep + rest).strip()
    return text if _looks_like_source(text) else None


def pictures(urls: list[str], dest: str) -> list[str]:
    """Attached pictures sent inline, written to `dest`. Only inline data: a URL or path in a
    message is not ours to open."""
    os.makedirs(dest, exist_ok=True)
    out = []
    for url in urls:
        got = _DATA.match(url)
        if got and got.group(1).lower() in _EXT:
            handle, path = tempfile.mkstemp(suffix=_EXT[got.group(1).lower()], dir=dest)
            with os.fdopen(handle, "wb") as f:
                f.write(base64.b64decode(got.group(2)))
            out.append(path)
    return out
