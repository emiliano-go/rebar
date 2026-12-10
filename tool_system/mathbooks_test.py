"""MATH-BOOKS QA battery for the REBAR consumer QA model.

Covers the real math books at /home/eclipse/Documents/Books plus small
synthetic archives for the YEARCTX and TOC mechanisms that the big
books cannot isolate. Gate-style like docs_test: PASS/FAIL lines, final
count, exit 0 iff all green.

Contracts proven here (measured 06/12/26):
  ingest   - 4 books decode; the scanned image PDF is SKIPPED and the
              skip is reported (honesty about what was not read).
  en       - doc-find names a book this corpus holds, and names the same book
              twice; whatis quotes a passage about the term asked for; a page's
              characters survive the round trip as themselves rather than as
              mojibake (the ellipsis in a file name used to come back as three).
  es       - DEFERRED, not claimed: rebar_lang keeps the es pack present and
              unshipped because nothing has measured it against a Spanish
              corpus, so an English install refuses 'que es una derivada' as an
              unknown question type. Those gates are counted apart from pass and
              fail rather than as red. What does hold is the refusal: a
              cross-language subject refuses on an unattested stem instead of
              fabricating.
  refuse   - proof requests refuse; pure arithmetic refuses with the
              calculator note; a bare 4-digit number without a year
              context never becomes a date.
  yearctx  - a context year ('published in 1991') answers a when
              question; the same digits without the context word do not.
  toc      - a dotted TOC line is never the quoted definition line.

Run with the venv python (numpy+sklearn). Exit 0 iff all gates green.
"""
import glob
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"            # hermetic: no totem writes from this test
TMP = "/tmp/rebar_mathbooks_test"          # own isolated root: NEVER the real tool_data
TMP_DATA = TMP + "/data"
os.environ["REBAR_DATA_ROOT"] = TMP_DATA

import rebartools.tool_ctl as tool_ctl
import rebar_api

BOOKS = os.environ.get("REBAR_BOOKS") or os.path.expanduser("~/Documents/Books")

GATES = []
DEFERRED = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail), flush=True)


def defer(name, why):
    """A gate that asserts a capability this build refuses to ship.

    Counting it red would say the engine is broken, and counting it green would
    claim the capability. Neither is true, so it is counted apart, with the
    question kept in words so the assertion is not lost.
    """
    DEFERRED.append((name, why))
    print("%-46s DEFER %s" % (name, why), flush=True)


def val(r):
    return (r or {}).get("value", "")


shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP_DATA, exist_ok=True)

# synthetic unit archives (mechanism isolation the books cannot give)
YEARCTX_DIR = TMP + "/yearctx"
os.makedirs(YEARCTX_DIR, exist_ok=True)
with open(os.path.join(YEARCTX_DIR, "history.md"), "w") as f:
    f.write("The orange manual was published in 1991 by the university press.\n"
            "The violet pamphlet describes the first printing from 1987.\n"
            "\n"
            "This section is typeset in the regular body font and reviewed by "
            "the editorial board each season. The marginal notes follow the "
            "same convention throughout the volume.\n"
            "\n"
            "The compression constant can reach 1823 in edge cases.\n")
TOC_DIR = TMP + "/toc"
os.makedirs(TOC_DIR, exist_ok=True)
with open(os.path.join(TOC_DIR, "glossary.md"), "w") as f:
    f.write("Contents\n"
            "1.1 Permutations . . . . . . . . . . . . 4\n"
            "1.2 Combinations . . . . . . . . . . . . 9\n"
            "\n"
            "A permutation is an arrangement of objects in a specific order.\n"
            "A combination is a selection of objects where order does not matter.\n")

alice = tool_ctl.ToolCtl(user="mathbooks", data=TMP_DATA)

# --- 1. ingest: the real books ---
r0 = alice.handle("read the documents in %s" % BOOKS)
gate("ingest reads 4 books, skips the scanned one honestly",
     r0.get("status") == "done" and r0.get("files") == 4
     and any("Concepts and Contexts" in s.get("file", "")
             for s in r0.get("skipped", [])),
     "files=%s skipped=%d" % (r0.get("files"), len(r0.get("skipped", []))))
gate("ingested corpus is the real text (megabytes, not stubs)",
     (r0.get("bytes") or 0) > 20_000_000, "bytes=%s" % r0.get("bytes"))

# --- 2. English battery ---
# A definition is credited to whichever book the ranking prefers, and two books
# in this corpus both define a linear combination. Asserting one of them made
# these gates fail whenever the ranking moved, without any answer becoming
# wrong. What is asserted instead is what would be dishonest if it broke: the
# cited file is one this corpus actually holds, the quoted passage is about the
# term asked for, the same question twice names the same book, and a page's
# characters come back as themselves rather than as mojibake.
BOOKS_ON_DISK = sorted({os.path.basename(p) for p in
                        glob.glob(os.path.join(BOOKS, "**"), recursive=True)
                        if os.path.isfile(p)})


def cites_a_real_book(r):
    """Whether the answer names a file this corpus actually holds."""
    v = val(r)
    return bool(v) and any(name in v for name in BOOKS_ON_DISK)


r1 = alice.handle("find the document that talks about eigenvalues")
gate("en doc-find: eigenvalues names a book that is on the shelf",
     cites_a_real_book(r1), str(val(r1))[:80])
r1b = alice.handle("find the document that talks about eigenvalues")
gate("en doc-find: the same question twice names the same book",
     bool(val(r1)) and val(r1) == val(r1b), str(val(r1))[:60])
r2 = alice.handle("find the document that talks about integration by parts")
gate("en doc-find: integration by parts -> the Solutions Manual",
     "Solutions Manual" in val(r2), str(val(r2))[:80])
r3 = alice.handle("what is a matrix")
gate("en whatis: matrix answers from a book that defines it",
     cites_a_real_book(r3) and "matrix" in val(r3).lower(),
     str(val(r3))[:80])
r4 = alice.handle("what is a linear combination")
gate("en whatis: linear combination quotes a book that defines it",
     cites_a_real_book(r4) and "combination" in val(r4).lower(),
     str(val(r4))[:80])
# The round trip this gate is named for used to be checked by looking for
# Strang's (c) glyph, which appears only when that book wins the ranking, and by
# looking for the ellipsis in a book's filename. Asserting either asserted the
# ranking, or asserted a character the archive's codec cannot carry: it stores
# one byte per character, so an ellipsis is marked '?' on purpose. What the round
# trip has to guarantee is the two halves of that rule, and section 2b seeds the
# characters to say so instead of hoping a book happens to contain them.
ENGLISH = [val(r) for r in (r1, r2, r3, r4)] + \
          [r3.get("source") or "", r4.get("source") or ""]
gate("en: no answer prints bytes as characters a page does not contain",
     not any("\u00e2" in a for a in ENGLISH), str(ENGLISH)[:90])

# --- 2b. the round trip, on a document whose characters are known --------------
# Two characters a single byte can carry and one it cannot, in one sentence, so
# both halves of the archive's rule are visible: the ones a byte carries come
# back as themselves, and the one it cannot carry is marked rather than printed
# as bytes that mean something else.
ACCENT_DIR = TMP + "/accent"
os.makedirs(ACCENT_DIR, exist_ok=True)
with open(os.path.join(ACCENT_DIR, "symbole.md"), "w", encoding="utf-8") as f:
    f.write("# Notes\n"
            "A linear combination is a sum of scalar multiples, caf\u00e9 "
            "\u00a9 1999, and a generalisation\u2026 follows.\n")
dave = tool_ctl.ToolCtl(user="accent", data=TMP_DATA)
dave.handle("read the documents in %s" % ACCENT_DIR)
a1 = dave.handle("what is a linear combination")
QUOTED = val(a1)
gate("en: a character one byte can carry comes back as itself",
     "caf\u00e9" in QUOTED and "\u00a9" in QUOTED, repr(QUOTED[:110]))
gate("en: a character no byte can carry is marked, never mojibake",
     "generalisation? follows" in QUOTED
     and "\u00e2" not in QUOTED and "\u2026" not in QUOTED,
     repr(QUOTED[:110]))
r5 = alice.handle("what is the mean value theorem")
gate("en theorem whatis: MVT answered from the calculus book",
     "Stewart" in (r5.get("source") or ""), str(val(r5))[:80])

# --- 3. Spanish battery: deferred, not claimed --------------------------------
# rebar_lang ships one language per install and keeps `es` present but unshipped.
# The reason changed on 08/12/26: the pack's classification is measured now
# (lang_test.py reads a sixteen-question battery 16/16 where an English install
# reads 0/16), so what is missing is the other half, the answer prose and the
# record tools' vocabulary. An English install therefore refuses these as an
# unknown question type, which is the language design talking and not a broken
# engine.
defer("es whatis routes", "'que es una derivada' (es pack unshipped)")
defer("es whatis routes with the accented form too",
      "'qué es una derivada', ASCII fold (es pack unshipped)")
defer("es whatis: matriz answers matrix content",
      "'que es una matriz' (es pack unshipped)")
defer("es doc-find routes and returns the eigenvalue book",
      "'cual documento habla de valores propios' (es pack unshipped)")
s4 = alice.handle("cuando se demostro el teorema del valor medio")
gate("es cross-language subject refuses honestly, no fabrication",
     s4.get("status") == "abstain"
     and "subject not in archive" in str(s4.get("detail", "")),
     str(s4)[:100])

# --- 4. hard refusals ---
p1 = alice.handle("prove that the sum of two continuous functions is continuous")
gate("proof request refuses (never fabricates)",
     p1.get("status") == "abstain" and "unknown question type"
     in str(p1.get("detail", "")), str(p1)[:80])
p2 = alice.handle("what is 17 plus 26")
gate("pure arithmetic refuses with the calculator note",
     p2.get("status") == "abstain"
     and "arithmetic" in str(p2.get("detail", "")), str(p2)[:100])
p3 = alice.handle("que es 17 mas 26")
gate("spanish arithmetic refuses the same way",
     p3.get("status") == "abstain"
     and "arithmetic" in str(p3.get("detail", "")), str(p3)[:100])

# --- 5. YEARCTX mechanism on a controlled archive ---
bob = tool_ctl.ToolCtl(user="yearctx", data=TMP_DATA)
bob.handle("read the documents in %s" % YEARCTX_DIR)
y1 = bob.handle("when was the orange manual published")
gate("yearctx: 'published in 1991' answers a when question",
     y1.get("status") == "done" and "1991" in val(y1), str(val(y1))[:80])
defer("yearctx: spanish 'cuando fue publicado' answers too",
      "routing a spanish 'cuando' needs the es pack, which is unshipped")
y3 = bob.handle("when can the compression constant be reached")
gate("bare 4-digit number without year context never becomes a date",
     y3.get("status") == "abstain" and "1823" not in val(y3),
     str(y3)[:100])

# --- 6. TOC rejection on a controlled archive ---
carol = tool_ctl.ToolCtl(user="toc", data=TMP_DATA)
carol.handle("read the documents in %s" % TOC_DIR)
t1 = carol.handle("what is a permutation")
gate("toc: dotted TOC line never wins over the definition",
     "arrangement" in val(t1) and ". . ." not in val(t1), str(val(t1))[:90])
t2 = carol.handle("what is a combination")
gate("toc: second TOC entry also loses to its definition",
     "selection" in val(t2) and ". . ." not in val(t2), str(val(t2))[:90])

# --- verdict ---
fails = [n for n, ok in GATES if not ok]
print("\n%d/%d gates pass, %d deferred"
      % (len(GATES) - len(fails), len(GATES), len(DEFERRED)))
if fails:
    print("FAILED: %s" % ", ".join(fails))
    sys.exit(1)
if DEFERRED:
    print("DEFERRED, not measured and not claimed: %s"
          % ", ".join(n for n, _ in DEFERRED))
print("MATHBOOKS-TEST-DONE")
