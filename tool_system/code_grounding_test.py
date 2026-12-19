#!/usr/bin/env python3
"""code_grounding_test: the deterministic code-grounding gate.

The code lane's contract is copy, not generation: the command kind comes from
the user's own words, every slot value is read out of the same sentence, and a
mis-copied token is resolved against the repository's own identifiers. This
suite pins that contract where production reads it - ``core_py/code_ground.py``
and the parsers in ``core_py/code_commands.py`` - on inputs the strict grammar
loses:

  A  the gate's primitives: glued keywords, fuzzy slots, rename pairs,
     repository vocabulary, payload protection;
  B  the production parsers: review/outline/explain/generate/scaffold each
     recognise a typo'd sentence and carry the copied values;
  C  guardrails: an ordinary request never becomes a code command, and the
     strict grammar is still the first word;
  D  code payloads are copied verbatim, never "repaired";
  E  determinism and a bounded cost per command.

No checkpoint, no GPU, no network. Run:
  python3 tool_system/code_grounding_test.py
Exit 0 = all gates pass.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core_py import code_commands as cc  # noqa: E402
from core_py import code_ground as cg  # noqa: E402

PASS = FAIL = 0

FILES = ["src/roles.py", "internal/ddl.go", "app/server.py",
         "tests/test_policy.py", "scripts/generate_seo.py", "pkg/reader.rs",
         "docs/architecture.md"]
VOCAB = cg.vocab_from_files(FILES)

PARSERS = (cc.generate_command, cc.scaffold_command, cc.outline_command,
           cc.review_command)


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:220]))


def parse(text, vocab=VOCAB, fuzzy=True):
    """(parser name, result) for the first production parser that accepts."""
    for fn in PARSERS:
        got = fn(text, vocab=vocab, fuzzy=fuzzy)
        if got is not None:
            return fn.__name__, got
    return None, None


def main():
    # ---------------------------------------------------------------- A
    gate("A vocab keeps a relative path suffix",
         "tests/test_policy.py" in VOCAB, sorted(VOCAB)[:8])
    gate("A vocab keeps the stem and its pieces",
         {"test_policy", "policy", "reader"} <= VOCAB)
    gate("A glued keywords are split",
         cg.unglue(cg.words("ledgerfrom src/roles.pyrenaming users tto audit"))
         == ["ledger", "from", "src/roles.py", "renaming", "users", "to",
             "audit"])
    slots = cg.source_slots(
        "scaffold app from src/roles.py, pkg/reader.rs renaming a to b and c to d")
    gate("A every template after from is read",
         slots["templates"] == ["src/roles.py", "pkg/reader.rs"],
         slots["templates"])
    gate("A every rename pair is read",
         slots["rename_pairs"] == [("a", "b"), ("c", "d")],
         slots["rename_pairs"])
    gate("A a typo'd keyword is still a keyword",
         cg.source_slots("generate x frrom pkg/reader.rs")["path"]
         == "pkg/reader.rs")
    gate("A repair resolves a one-edit path",
         cg.repair("tests/test_olicy.py", VOCAB) == "tests/test_policy.py")
    gate("A repair never invents a far name",
         cg.repair("completely_different_name", VOCAB)
         == "completely_different_name")
    payload = "from os import path\npath.join('a', 'b')"
    fixed = cg.normalise_command("review this code: " + payload, vocab=VOCAB)
    gate("A normalisation leaves the code payload verbatim",
         fixed.endswith(payload), fixed)

    # ---------------------------------------------------------------- B
    name, got = parse("generate reader frrom pkg/reader.rs")
    gate("B generate: a doubled byte on 'from'",
         name == "generate_command" and got["template"] == "pkg/reader.rs"
         and got["new_name"] == "reader", got)
    name, got = parse("generate reader frompkg/reader.rs")
    gate("B generate: a lost space before the template",
         name == "generate_command" and got["template"] == "pkg/reader.rs",
         got)
    name, got = parse("stamp wire from docs/architectur.md")
    gate("B generate: a synonym verb and a repaired path",
         name == "generate_command"
         and got["template"] == "docs/architecture.md", got)
    name, got = parse("bootstrap ledgerfrom tests/test_policy.py "
                      "renaming handler to policy")
    gate("B scaffold: a synonym, a glued keyword and a rename",
         name == "scaffold_command" and got["name"] == "ledger"
         and got["templates"] == "tests/test_policy.py"
         and "renaming handler to policy" in got["command"], got)
    name, got = parse("scaffold app from src/roles.py, pkg/reader.rs")
    gate("B scaffold: a template list survives",
         name == "scaffold_command"
         and got["templates"] == "src/roles.py, pkg/reader.rs", got)
    name, got = parse("walk me through src/roles.py")
    gate("B outline: a synonym phrase names the command",
         name == "outline_command" and got["path"] == "src/roles.py", got)
    name, got = parse("outlnie docs/architecture.md")
    gate("B outline: a transposed verb",
         name == "outline_command"
         and got["path"] == "docs/architecture.md", got)
    name, got = parse("chek tests/test_olicy.py")
    gate("B review: a typo'd verb and path",
         name == "review_command"
         and got["path"] == "tests/test_policy.py", got)
    name, got = parse("review pkg/reader.rrs for security")
    gate("B review: security mode keeps its qualifier",
         name == "review_command" and got["security"] is True
         and got["path"] == "pkg/reader.rs"
         and "for security" in got["command"], got)
    name, got = parse("explain this python code: def f(x): return x + 1")
    gate("B explain: a snippet keeps its payload",
         name == "outline_command" and got["kind"] == "explain"
         and got["payload"] == "def f(x): return x + 1", got)

    # ---------------------------------------------------------------- C
    for text in ("add milk to my shopping list", "review my meeting notes",
                 "can you check the build", "review the expenses report",
                 "generate a function that sorts a list",
                 "create a new file from the template"):
        name, got = parse(text)
        gate("C not a code command: %r" % text, name is None, got)
    name, got = parse("explain the concept of recursion")
    gate("C a concept explain has no path to open",
         name == "outline_command" and got["path"] is None, got)
    gate("C strict grammar still loses a typo'd sentence",
         parse("generate reader frrom pkg/reader.rs", fuzzy=False)[0] is None)

    # ---------------------------------------------------------------- D
    code = "def f(x):\n    return x  # frrom the caller"
    name, got = parse("review this code: " + code)
    gate("D a review snippet is not repaired",
         name == "review_command" and code in got["command"], got)
    name, got = parse("explain this code: " + code)
    gate("D an explain snippet is not repaired",
         name == "outline_command" and got["payload"] == code, got)

    # ---------------------------------------------------------------- E
    once = parse("scaffold ledger from src/roles.py renaming a to b")
    twice = parse("scaffold ledger from src/roles.py renaming a to b")
    gate("E the same sentence grounds the same way", once == twice)
    big = cg.vocab_from_files(["pkg/module_%04d/file_%04d.py" % (i, i)
                              for i in range(2000)])
    started = time.perf_counter()
    for _ in range(20):
        parse("generate reader from pkg/reader.rs renaming a to b", vocab=big)
    per_call = (time.perf_counter() - started) / 20.0
    print("     (cost with a %d-entry vocabulary: %.1f ms/command)"
          % (len(big), 1000 * per_call))
    gate("E one command costs under 100 ms with a 4000-entry vocabulary",
         per_call < 0.100, "%.1f ms" % (1000 * per_call))

    print("CODE-GROUNDING-TEST %d pass, %d fail" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
