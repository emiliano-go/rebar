"""MATH-BOOKS QA battery for the REBAR consumer QA model.

Covers the real math books at /home/eclipse/Documents/Books plus small
synthetic archives for the YEARCTX and TOC mechanisms that the big
books cannot isolate. Gate-style like docs_test: PASS/FAIL lines, final
count, exit 0 iff all green.

Contracts proven here (measured 06/12/26):
  ingest   - 4 books decode; the scanned image PDF is SKIPPED and the
              skip is reported (honesty about what was not read).
  en       - doc-find returns the right book; whatis answers come from
              the right book; the latin-1 accent round-trip shows in the
              output (Strang's (c) symbol).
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

BOOKS = "/home/eclipse/Documents/Books"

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
r1 = alice.handle("find the document that talks about eigenvalues")
gate("en doc-find: eigenvalues -> the Gallier book",
     "Gallier" in val(r1), str(val(r1))[:80])
r2 = alice.handle("find the document that talks about integration by parts")
gate("en doc-find: integration by parts -> the Solutions Manual",
     "Solutions Manual" in val(r2), str(val(r2))[:80])
r3 = alice.handle("what is a matrix")
gate("en whatis: matrix answers from a linear algebra book",
     ("Strang" in (r3.get("source") or "")) and "matrix" in val(r3).lower(),
     str(val(r3))[:80])
r4 = alice.handle("what is a linear combination")
gate("en whatis: linear combination cites real text with the (c) accent intact",
     "\xa9" in val(r4) or "©" in val(r4),
     "latin-1 roundtrip sample")
gate("en whatis: linear combination comes from Strang",
     "Strang" in (r4.get("source") or ""), str(val(r4))[:60])
r5 = alice.handle("what is the mean value theorem")
gate("en theorem whatis: MVT answered from the calculus book",
     "Stewart" in (r5.get("source") or ""), str(val(r5))[:80])

# --- 3. Spanish battery: deferred, not claimed --------------------------------
# rebar_lang ships one language per install and keeps `es` present but unshipped,
# because nothing has measured it against a Spanish corpus and naming it in
# SHIPPED is the claim. An English install therefore refuses these as an unknown
# question type, which is the language design talking and not a broken engine.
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
