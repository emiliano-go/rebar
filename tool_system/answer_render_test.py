"""The canonical answer surface: value in, page furniture out.

Every check is synthetic and gold-blind: the rules are statements about
answer surfaces ("an answer is not a paragraph", "an annotation is not the
answer"), so the battery asserts them on made-up strings, never on a
benchmark row or an expected answer.  It also asserts the negative space:
units, ranges, currency and identifiers survive unchanged.
"""
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core_py import answer_render as R  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def canon(name, text, want):
    check(name, R.canonical_answer(text), want)


# ---- one rule at a time ---------------------------------------------------
canon("a clean answer is unchanged", "Data Analysis using Python webinar",
      "Data Analysis using Python webinar")
canon("the tool's note tail is not the answer",
      "music shop on Main St\n\nRelated from your notes: guitar = clean "
      "(facts, your own record)", "music shop on Main St")
canon("a short note tail is not the answer",
      "25\n\nFrom your notes: postcards", "25")
canon("the summary refusal is not the answer",
      "four meetings\n\n*(I don't write summaries - this is the grounded "
      "extract from the archive.)*", "four meetings")
canon("citation extras are not the answer",
      "the warranty covers motor failures\n- From *mixer.md*: two years "
      "from purchase", "the warranty covers motor failures")
canon("the ask-back is not the answer",
      "H064 is a hub\n\nWant to know about **H065**?", "H064 is a hub")
canon("first paragraph only", "the mixer costs 40 dollars\n\nit was bought "
      "in March", "the mixer costs 40 dollars")
canon("a structured explanation is kept whole",
      "`a.py:8` **function f**\n  signature: `f(x)`\n"
      "  calls: `g` (b.py:2)\n```python\ndef f(x):\n    return x\n```",
      "`a.py:8` **function f**\n  signature: `f(x)`\n"
      "  calls: `g` (b.py:2)\n```python\ndef f(x):\n    return x\n```")
canon("a markdown list is kept whole",
      "import edges:\n  - `a.py` -> `b.py`\n  - `b.py` -> `c.py`",
      "import edges:\n  - `a.py` -> `b.py`\n  - `b.py` -> `c.py`")
canon("a file label is not the first paragraph",
      "**s000.md**\n\nI have two cats.", "I have two cats.")
canon("a heading is not the first paragraph",
      "### session 3\n\nthe plumber charged 40 dollars",
      "the plumber charged 40 dollars")
canon("a lead-in is a wrapper", "The answer is: 42", "42")
canon("an answer label is a wrapper", "Answer: 42", "42")
canon("one list marker", "- 42", "42")
canon("one numbered marker", "3. 42", "42")
canon("a decimal is not a list marker", "1.5 million", "1.5 million")
canon("the echoed possessive", "my Spanish classes", "Spanish classes")
canon("our is the same echo", "our wedding venue", "wedding venue")
canon("a possessive inside the answer stays",
      "the dentist took my tooth", "the dentist took my tooth")
canon("one matching quote pair", "\"the blue car\"", "the blue car")
canon("an inner quote stays", "the \"blue\" car", "the \"blue\" car")
canon("a trailing apostrophe is not a quote", "the students' books",
      "the students' books")
canon("a fenced diagram is content, not a paragraph",
      "**queue** - 3 steps:\n1. one\n\n```mermaid\nflowchart TD\n"
      "    n1[\"one\"]\n```\n\n*From q.md.*",
      "**queue** - 3 steps:\n1. one\n\n```mermaid\nflowchart TD\n"
      "    n1[\"one\"]\n```\n\n*From q.md.*")

# ---- values, units and identifiers are never rewritten --------------------
for value in ("$1,300", "10-12 hours", "70-200mm zoom lens", "5 ounces",
              "03/09/28", "H064", "40%", "Ford F-150 pickup truck",
              "2,000 dollars (sum of 800 + 1200)"):
    canon("value preserved: %s" % value, value, value)
canon("a note after a value keeps the value",
      "$750\n\nRelated from your notes: boots = $25", "$750")
# Markdown escaping belongs to the renderer, not to the value it renders.
canon("an escaped identifier is the identifier",
      "Jessica Poole (@jessica\\_poole\\_jewellery)",
      "Jessica Poole (@jessica_poole_jewellery)")
canon("an escaped asterisk is a literal one", "5 \\* 3 grid", "5 * 3 grid")
canon("a backslash before a letter is content",
      "C:\\Users\\eclipse", "C:\\Users\\eclipse")
# An answer phrase ends on a content word, not on the glue of the next clause.
canon("a dangling tail is not part of the value",
      "70-200mm zoom lens at a", "70-200mm zoom lens")
canon("a trailing preposition goes too", "the box on the shelf in",
      "the box on the shelf")
canon("a value that ends on a word is untouched",
      "Kansas City Masterpiece BBQ", "Kansas City Masterpiece BBQ")

# ---- idempotence and shape ----------------------------------------------
messy = ("  - The answer is: \"my Spanish classes\"\n\n"
         "Related from your notes: classes = Tuesdays")
once = R.canonical_answer(messy)
check("messy sample canonicalises", once, "Spanish classes")
check("canonicalisation is idempotent", R.canonical_answer(once), once)
check("non-strings pass through", R.canonical_answer(None), None)
check("empty stays empty", R.canonical_answer("  "), "  ")

answer, note = R.split_annotation("25\n\nRelated from your notes: x = y")
check("split keeps the answer", answer, "25")
check("split returns the annotation", note, "Related from your notes: x = y")
check("split with no annotation", R.split_annotation("25"), ("25", None))

# ---- the result wrapper leaves refusals alone -----------------------------
check("an answer result is rendered",
      R.canonical_result(("answer", "my Spanish classes", None)),
      ("answer", "Spanish classes", None))
check("a conflict result is rendered",
      R.canonical_result(("conflict", "- two values", ("a", "b"))),
      ("conflict", "two values", ("a", "b")))
check("an abstention reason is untouched",
      R.canonical_result(("abstain", "no money near anchor", None)),
      ("abstain", "no money near anchor", None))
check("a short tuple is untouched", R.canonical_result(("answer",)),
      ("answer",))

# ---- it is a general renderer, not a question-aware one -------------------
params = list(inspect.signature(R.canonical_answer).parameters)
check("canonical_answer takes only the text", params, ["text"])

print("ANSWER-RENDER-TEST-DONE %s" % ("PASS" if not fail else "FAIL"))
sys.exit(1 if fail else 0)
