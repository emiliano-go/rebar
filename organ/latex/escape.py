"""Escaping and inline-markup conversion.

Plain text is escaped character by character. Inline spans (`code`, $math$,
**bold**, *italic*, [text](url)) are recognised first so that their content is
not escaped twice. Unicode punctuation that pdflatex cannot typeset is mapped to
TeX commands; other unknown non-ASCII characters are passed through and the
compile gate will catch them ("Unicode character ... not set up").
"""
from __future__ import annotations

import re
import unicodedata

_ESC = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "#": r"\#",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}

_UNI = {
    "“": "``", "”": "''", "‘": "`", "’": "'",
    "–": "--", "—": "---", "…": r"\ldots{}",
    "•": r"\textbullet{}", "°": r"\textdegree{}",
    "€": r"\texteuro{}", " ": "~", "§": r"\S{}",
    "·": r"\textperiodcentered{}", "−": r"\ensuremath{-}",
    "×": r"\texttimes{}", "→": r"\ensuremath{\rightarrow}",
    "√": r"\ensuremath{\surd}", "±": r"\ensuremath{\pm}",
    "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}",
    "≠": r"\ensuremath{\ne}", "∞": r"\ensuremath{\infty}",
    "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}",
    "γ": r"\ensuremath{\gamma}", "π": r"\ensuremath{\pi}",
    "σ": r"\ensuremath{\sigma}", "λ": r"\ensuremath{\lambda}",
    "μ": r"\ensuremath{\mu}", "Δ": r"\ensuremath{\Delta}",
}


def escape_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    out = []
    for ch in s:
        # Control characters (pdftotext artifacts such as form feeds) are not
        # source words; they are dropped rather than typeset.
        if unicodedata.category(ch) == "Cc" and ch not in "\n\t":
            continue
        if ch in _ESC:
            out.append(_ESC[ch])
        elif ch in _UNI:
            out.append(_UNI[ch])
        else:
            out.append(ch)
    return "".join(out)


_SPAN = re.compile(
    r"`(?P<code>[^`]+)`"
    r"|\$(?P<math>[^$\n]+?)\$"
    r"|\*\*(?P<bold>[^*\n]+?)\*\*"
    r"|(?<![\w*])\*(?P<ital>[^*\n]+?)\*(?![\w*])"
    r"|(?<![\w_])_(?P<ital2>[^_\n]+?)_(?![\w_])"
    r"|\[(?P<lt>[^\]\n]+)\]\((?P<url>https?://[^)\s]+)\)"
    r"|\{\?(?P<unc>[^?\n]+?)\?\}"
)


def inline_to_latex(s: str) -> str:
    out = []
    pos = 0
    for m in _SPAN.finditer(s):
        out.append(escape_text(s[pos:m.start()]))
        if m.group("code") is not None:
            out.append(r"\texttt{" + _code_escape(m.group("code")) + "}")
        elif m.group("math") is not None:
            out.append("$" + m.group("math") + "$")
        elif m.group("bold") is not None:
            out.append(r"\textbf{" + inline_to_latex(m.group("bold")) + "}")
        elif m.group("ital") is not None:
            out.append(r"\emph{" + inline_to_latex(m.group("ital")) + "}")
        elif m.group("ital2") is not None:
            out.append(r"\emph{" + inline_to_latex(m.group("ital2")) + "}")
        elif m.group("unc") is not None:
            out.append(r"\uncertain{" + escape_text(m.group("unc")) + "}")
        elif m.group("lt") is not None:
            out.append(r"\href{" + m.group("url") + "}{" + escape_text(m.group("lt")) + "}")
        pos = m.end()
    out.append(escape_text(s[pos:]))
    return "".join(out)


def _code_escape(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return "".join(_ESC.get(c, c) if c not in "\\{}" else _ESC[c] for c in s)


def plain_text(s: str) -> str:
    """Source words with markup removed (used as the fidelity reference)."""
    s = re.sub(r"\{\?([^?\n]+?)\?\}", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*\n]+?)\*\*", r"\1", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"\1", s)
    s = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", r"\1", s)
    return s
