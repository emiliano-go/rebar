# Proven in proofs/RebarWriter.lean
"""LaTeX output layer: this branch reports in LaTeX, never markdown.

Every measurement the math branch produces (corpus statements, gold
proofs, model attempts, Lean diagnostics, per-round verdicts) is
rendered into a standalone LaTeX document. ``render_report`` writes
``report.tex``; ``pdflatex`` turns it into the PDF the branch delivers.

Lean is not ASCII: ``∃``, ``ℝ``, ``⟨⟩`` and ``𝓝`` are part of the source, and
a report that transliterates them is not showing the proof Lean saw. Each
symbol is typeset through lstlisting's ``literate`` table - replaced by the
same symbol in math mode - and a gate in ``test_math`` fails when a corpus
carries a character the table does not know. This host's lualatex has no
font metrics and its xelatex has no format file, so pdflatex plus literate
is the engine that works here.
"""

import os


LITERATE = {
    "∃": r"$\exists$", "∀": r"$\forall$", "ℝ": r"$\mathbb{R}$",
    "ℕ": r"$\mathbb{N}$", "ℤ": r"$\mathbb{Z}$", "ℚ": r"$\mathbb{Q}$",
    "𝕜": r"$\Bbbk$", "𝓝": r"$\mathcal{N}$", "⟨": r"$\langle$",
    "⟩": r"$\rangle$", "≤": r"$\le$", "≥": r"$\ge$", "≠": r"$\ne$",
    "→": r"$\to$", "↦": r"$\mapsto$", "↔": r"$\leftrightarrow$",
    "∧": r"$\wedge$", "∨": r"$\vee$", "¬": r"$\neg$", "∈": r"$\in$",
    "⊆": r"$\subseteq$", "⊂": r"$\subset$", "∪": r"$\cup$", "∩": r"$\cap$",
    "∅": r"$\emptyset$", "∑": r"$\sum$", "∫": r"$\int$", "√": r"$\sqrt{}$",
    "·": r"$\cdot$", "π": r"$\pi$", "α": r"$\alpha$", "β": r"$\beta$",
    "λ": r"$\lambda$", "∂": r"$\partial$", "∞": r"$\infty$",
    "≈": r"$\approx$", "≃": r"$\simeq$", "∣": r"$\mid$", "≡": r"$\equiv$",
    "∘": r"$\circ$",
    "₀": r"$_0$", "₁": r"$_1$", "²": r"$^2$", "³": r"$^3$", "⁻": r"$^-$",
}


def literate_option():
    """lstlisting's literate list: the Unicode typeset as itself."""
    return " ".join("{%s}{{%s}}1" % (ch, rep)
                    for ch, rep in LITERATE.items())


PRELUDE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{listings}
\usepackage{xcolor}
\definecolor{ok}{RGB}{0,110,40}
\definecolor{bad}{RGB}{150,20,20}
\lstset{basicstyle=\ttfamily\footnotesize,breaklines=true,frame=single,
        columns=fullflexible,keepspaces=true,literate={%s}}
\newenvironment{statement}{\begin{quote}}{\end{quote}}
\newcommand{\ok}{\textcolor{ok}{\textbf{passed}}}
\newcommand{\nok}{\textcolor{bad}{\textbf{failed}}}
\title{REBAR-math: recursive proof repair with a Lean oracle}
\author{the rebar-math branch}
\begin{document}
\maketitle
""" % literate_option()

POSTLUDE = "\n\\end{document}\n"


def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    s = s.replace("~", r"\textasciitilde{}")
    s = s.replace("^", r"\textasciicircum{}")
    return s


def listing(code, title=None):
    head = "" if title is None else "\\paragraph*{%s}\n" % esc(title)
    return "%s{\\small\\begin{lstlisting}\n%s\n\\end{lstlisting}}\n" % (
        head, code)


def item_section(item, result):
    out = ["\\section*{%s}" % esc(item["id"])]
    if item.get("latex"):
        out.append("\\begin{statement}%s\\end{statement}" % item["latex"])
    out.append(listing("%s%s := %s" % (item.get("prelude", ""),
                                       item["statement"], item["gold"]),
                       "statement and its verified proof"))
    verdict = "\\ok{} in round %d" % result["passed_round"] \
        if result["passed"] else "\\nok{} in %d rounds" % len(result["rounds"])
    out.append("Verdict: %s.\n" % verdict)
    for rnd in result["rounds"]:
        out.append("\\paragraph*{round %d}" % rnd["round"])
        for a in rnd["attempts"][:2]:
            out.append(listing(a["text"] or " ", "model attempt %d"
                               % (a["k"] + 1)))
            if a["errors"]:
                out.append(listing("\n".join(a["errors"]),
                                   "Lean diagnostics"))
    return "".join(out)


def summary_table(items, results):
    rows = []
    for item in items:
        r = results[item["id"]]
        used = sum(len(rnd["attempts"]) for rnd in r["rounds"])
        pr = str(r["passed_round"]) if r["passed_round"] else "--"
        rows.append("%s & %s & %d & %d \\\\" % (
            esc(item["id"]),
            "\\ok" if r["passed"] else "\\nok",
            used, int(pr) if pr != "--" else 0))
    return ("\\section*{Summary}\n"
            "\\begin{tabular}{llrr}\n"
            "\\hline\nitem & verdict & attempts & round \\\\\n\\hline\n"
            + "\n".join(rows) +
            "\n\\hline\n\\end{tabular}\n")


def render_report(items, results, summary, path):
    """Write the full LaTeX report for one repair run."""
    lines = [PRELUDE]
    lines.append(
        "\\noindent Model: \\texttt{%s}. Oracle: %s. "
        "Loop: %d round(s), %d candidate(s) per round, %d bytes per "
        "candidate. Corpus: %s, %d statements, every gold proof verified by "
        "oracle before the run.\n"
        % (esc(summary["ckpt"]),
           esc(summary.get("project", "core Lean")), summary["rounds"],
           summary["candidates"], summary["bytes"],
           esc(summary.get("corpus", "math")), len(items)))
    lines.append(summary_table(items, results))
    for item in items:
        lines.append(item_section(item, results[item["id"]]))
    lines.append(POSTLUDE)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(lines))
    return path


if __name__ == "__main__":
    print(esc(r"For $n \in \mathbb{N}$: n_1 & 50% of ~ #2 \\ done"))
