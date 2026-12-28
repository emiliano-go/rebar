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
    "[": "{[}",   # a bare [ after \item or \\ would be an optional argument
    "]": "{]}",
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
    "ε": r"\ensuremath{\varepsilon}", "δ": r"\ensuremath{\delta}", "θ": r"\ensuremath{\theta}",
    "ν": r"\ensuremath{\nu}", "ρ": r"\ensuremath{\rho}", "τ": r"\ensuremath{\tau}",
    "φ": r"\ensuremath{\phi}", "ω": r"\ensuremath{\omega}", "ζ": r"\ensuremath{\zeta}",
    "η": r"\ensuremath{\eta}", "κ": r"\ensuremath{\kappa}", "ξ": r"\ensuremath{\xi}",
    "ψ": r"\ensuremath{\psi}", "Ω": r"\ensuremath{\Omega}", "Σ": r"\ensuremath{\Sigma}",
    "Π": r"\ensuremath{\Pi}", "Φ": r"\ensuremath{\Phi}", "Θ": r"\ensuremath{\Theta}",
    "Λ": r"\ensuremath{\Lambda}", "Γ": r"\ensuremath{\Gamma}", "∑": r"\ensuremath{\sum}",
    "∏": r"\ensuremath{\prod}", "∫": r"\ensuremath{\int}", "∂": r"\ensuremath{\partial}",
    "∇": r"\ensuremath{\nabla}", "∈": r"\ensuremath{\in}", "∉": r"\ensuremath{\notin}",
    "⇒": r"\ensuremath{\Rightarrow}", "⇔": r"\ensuremath{\Leftrightarrow}", "←": r"\ensuremath{\leftarrow}",
    "↔": r"\ensuremath{\leftrightarrow}", "∀": r"\ensuremath{\forall}", "∃": r"\ensuremath{\exists}",
    "∅": r"\ensuremath{\emptyset}", "∝": r"\ensuremath{\propto}", "≈": r"\ensuremath{\approx}",
    "≡": r"\ensuremath{\equiv}", "∼": r"\ensuremath{\sim}", "⋅": r"\ensuremath{\cdot}",
    "∘": r"\ensuremath{\circ}", "∧": r"\ensuremath{\wedge}", "∨": r"\ensuremath{\vee}",
    "¬": r"\ensuremath{\neg}", "∩": r"\ensuremath{\cap}", "∪": r"\ensuremath{\cup}",
    "⊂": r"\ensuremath{\subset}", "⊆": r"\ensuremath{\subseteq}", "∞": r"\ensuremath{\infty}",
    "′": "'", "″": "''", "⊕": r"\ensuremath{\oplus}", "⊗": r"\ensuremath{\otimes}",
    "⊥": r"\ensuremath{\perp}", "⟨": r"\ensuremath{\langle}", "⟩": r"\ensuremath{\rangle}",
    "≪": r"\ensuremath{\ll}", "≫": r"\ensuremath{\gg}", "¼": r"\textonequarter{}",
    "½": r"\textonehalf{}", "¾": r"\textthreequarters{}", "©": r"\textcopyright{}",
    "®": r"\textregistered{}", "™": r"\texttrademark{}", "£": r"\pounds{}", "¥": r"\textyen{}",
    "¢": r"\textcent{}",
}


# Private-use markers around text that OCR could not confirm. They are not
# printable characters, so they cannot collide with source text.
UNC_OPEN = "\ue000"
UNC_CLOSE = "\ue001"


def escape_text(s: str) -> str:
    # NFC only: NFKC would turn x^2 into x2 and 1/2 into 1/2 characters.
    s = unicodedata.normalize("NFC", s)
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
    # Inline math needs a non-space character just inside each $, and no digit
    # right after the closing $, so "$5 and $10" stays money, not math.
    r"|\$\$(?P<dmath>[^$\n]+?)\$\$"
    r"|(?<![\w$\\])\$(?!\s)(?P<math>[^$\n]+?)(?<!\s)\$(?![\d$])"
    r"|\\\((?P<pmath>.+?)\\\)"
    r"|\*\*(?P<bold>[^*\n]+?)\*\*"
    r"|(?<![\w*])\*(?P<ital>[^*\n]+?)\*(?![\w*])"
    r"|(?<![\w_])_(?P<ital2>[^_\n]+?)_(?![\w_])"
    r"|\[(?P<lt>[^\]\n]+)\]\((?P<url>https?://[^)\s]+)\)"
    r"|" + UNC_OPEN + r"(?P<unc>[^" + UNC_OPEN + UNC_CLOSE + r"\n]+?)" + UNC_CLOSE
)


def inline_to_latex(s: str) -> str:
    out = []
    pos = 0
    for m in _SPAN.finditer(s):
        out.append(escape_text(s[pos:m.start()]))
        if m.group("code") is not None:
            out.append(r"\texttt{" + _code_escape(m.group("code")) + "}")
        elif m.group("dmath") is not None:
            out.append("$" + m.group("dmath") + "$")
        elif m.group("math") is not None:
            out.append("$" + m.group("math") + "$")
        elif m.group("pmath") is not None:
            out.append("$" + m.group("pmath") + "$")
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


def flagged_to_latex(s: str) -> str:
    """Plain text with OCR flag markers: unconfirmed words become \\uncertain.
    No markdown is interpreted, so OCR output cannot switch on math or emphasis."""
    out = []
    for i, part in enumerate(re.split("[" + UNC_OPEN + UNC_CLOSE + "]", s)):
        if i % 2 == 1:
            out.append(r"\uncertain{" + escape_text(part) + "}")
        else:
            out.append(escape_text(part))
    return "".join(out)


def guard_line_start(s: str) -> str:
    """A * or [ at the start of a row or line would follow a \\ and be read as
    \\* or an optional argument. An empty group in front prevents that."""
    return "{}" + s if s[:1] in ("*", "[") else s


def _code_escape(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return "".join(_ESC.get(c, c) if c not in "\\{}" else _ESC[c] for c in s)


def plain_text(s: str) -> str:
    """Source words with markup removed (used as the fidelity reference)."""
    s = re.sub(UNC_OPEN + r"([^" + UNC_OPEN + UNC_CLOSE + r"\n]+?)" + UNC_CLOSE, r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*\n]+?)\*\*", r"\1", s)
    s = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"\1", s)
    s = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", r"\1", s)
    return s
