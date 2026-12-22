#!/usr/bin/env python3
"""Gates for the copy-based explanation engine (organ/explain.py).

Every gate is a property of the engine, not a benchmark number:

* a code card quotes the file's own signature and docstring, and a file
  outline names every top-level definition;
* callers are found from real usage lines, not from the definition itself;
* a missing symbol never becomes an invented definition;
* an error card quotes the exception line, resolves a local frame to its
  source, and adds no cause when no web evidence exists;
* a CLI card quotes the program's own help and abstains for a program it is
  not allowed to run;
* a comparison puts only quoted evidence in its table and says "no evidence"
  for a side that has none;
* a concept card quotes a definition, and the web layer being unreachable is
  an abstention with a reason, not a guess;
* the copy gate drops a row that is not a slice of the recorded evidence;
* the optional integrations (answer_plan, spanselect, web_fetch) are used
  when present and are never required;
* the same request twice renders the same card (no hidden state).

Run:
  python3 organ/explain_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

from organ import explain                      # noqa: E402
from organ import explain_card as C            # noqa: E402
from organ import explain_error as E           # noqa: E402
from organ import explain_web as W             # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


class Patched:
    """Temporarily replace a module attribute; restore it on exit."""

    def __init__(self, module, name, value):
        self.module, self.name, self.value = module, name, value
        self.old = None

    def __enter__(self):
        self.old = getattr(self.module, self.name)
        setattr(self.module, self.name, self.value)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.name, self.old)
        return False


def row(title, snippet, url=None):
    return {"title": title, "snippet": snippet,
            "url": url or ("https://example.org/%s" % title.split()[0].lower())}


def rows_for(mapping):
    """A _web_rows stand-in: {(substring): [rows]}, first match wins."""
    calls = []

    def fake(query, limit=3):
        calls.append(query)
        for needle, rows in mapping.items():
            if needle.lower() in query.lower():
                return rows[:limit], ""
        return [], "no web results"

    fake.calls = calls
    return fake


def make_workspace():
    root = tempfile.mkdtemp(prefix="explain_gates_")
    with open(os.path.join(root, "demo.py"), "w", encoding="utf-8") as fh:
        fh.write('"""Demo module for the gates."""\n\n\n'
                 "class Retry:\n"
                 '    """Retry with backoff."""\n\n'
                 "    def delay(self, attempt):\n"
                 "        return 0.1 * attempt\n\n\n"
                 "def add(a, b):\n"
                 '    """Return the sum of a and b."""\n'
                 "    return a + b\n\n\n"
                 "def multiply(a, b):\n"
                 '    """Return the product of a and b."""\n'
                 "    return a * b\n\n\n"
                 "def main():\n"
                 "    print(add(2, 3), multiply(2, 3))\n")
    with open(os.path.join(root, "parser.rs"), "w", encoding="utf-8") as fh:
        fh.write("/// A tiny parser.\n"
                 "pub struct Parser {\n    text: String,\n}\n\n"
                 "impl Parser {\n"
                 "    /// Read the next pair.\n"
                 "    pub fn next_pair(&mut self) -> Option<String> {\n"
                 "        Some(self.text.clone())\n"
                 "    }\n}\n")
    with open(os.path.join(root, "notes.json"), "w", encoding="utf-8") as fh:
        json.dump({"alpha": 1, "beta": {"x": 2}}, fh)
    return root


def main():
    ws = make_workspace()
    demo = os.path.join(ws, "demo.py")
    try:
        # ---------------------------------------------------------- code
        card = explain.answer("what does add do in %s" % demo, workspace_root=ws)
        text = card.render()
        gate("code: signature is quoted", "def add(a, b):" in text, text)
        gate("code: docstring is quoted", "Return the sum of a and b." in text)
        gate("code: answered, not abstained", not card.abstained, card.reason)
        gate("code: every row is a slice of evidence",
             all(card._supported(r.text) for s in card.sections for r in s.rows))
        gate("code: caller lines are cited",
             any("Callers" in s.title for s in card.sections))

        card = explain.answer("outline %s" % demo, workspace_root=ws)
        text = card.render()
        gate("code: outline names every top-level def",
             all(name in text for name in ("add", "multiply", "Retry", "main")),
             text)

        card = explain.answer("what does no_such_symbol_xyz do in %s" % demo,
                              workspace_root=ws)
        gate("code: a missing symbol is never invented",
             "def no_such_symbol_xyz" not in card.render()
             and (card.abstained or "not found" in card.render().lower()))

        card = explain.answer("what does add do", workspace_root=ws)
        gate("code: a bare symbol the workspace defines is code, not a concept",
             "def add(a, b):" in card.render(), card.render())

        card = explain.answer("explain %s" % os.path.join(ws, "notes.json"),
                              workspace_root=ws)
        gate("code: a JSON file lists its top-level keys",
             "alpha" in card.render() and "beta" in card.render(), card.render())

        # ---------------------------------------------------------- error
        with open(demo, encoding="utf-8") as fh:
            add_line = next(i for i, ln in enumerate(fh, 1)
                            if ln.strip() == "return a + b")
        trace = ('Traceback (most recent call last):\n'
                 '  File "/srv/app/main.py", line 42, in <module>\n'
                 '    total = add(items[0], items[1])\n'
                 '  File "%s", line %d, in add\n'
                 '    return a + b\n'
                 "TypeError: unsupported operand type(s) for +: 'int' and 'str'"
                 % (demo, add_line))
        with Patched(E, "_web_rows", rows_for({})):
            card = explain.answer(trace, workspace_root=ws)
        text = card.render()
        gate("error: the exception line is quoted",
             "TypeError: unsupported operand" in text, text)
        gate("error: a local frame shows its source",
             "return a + b" in text)
        gate("error: a frame is located by file and line", "demo.py" in text)
        gate("error: no cause is invented without evidence",
             "Likely cause" not in text and card.trace.get("cause"))
        gate("error: every row is a slice of evidence",
             all(card._supported(r.text) for s in card.sections for r in s.rows))

        with Patched(E, "_web_rows", rows_for({"TypeError": [row(
                "Python docs", "This happens because an int cannot be added "
                "to a str. Fix: $ python3 -c 'print(1)'")]})):
            card = explain.answer(trace, workspace_root=ws)
        text = card.render()
        gate("error: a cited cause is copied, not written",
             "Likely cause (cited)" in text
             and "an int cannot be added to a str" in text, text)
        gate("error: a fix is copied verbatim",
             "python3 -c 'print(1)'" in text, text)

        # ---------------------------------------------------------- cli
        with Patched(W, "_web_rows", rows_for({})):
            card = explain.answer("what does `python3 -m http.server` do?",
                                  workspace_root=ws)
        text = card.render()
        gate("cli: the program's own help is quoted", "--bind" in text, text)
        gate("cli: the source is the command that was run",
             "**Source**" in text and "python3 -m http.server --help" in text,
             text)
        argv, _help = W._safe_help(["tar", "-xzf", "archive.tar.gz"], ws)
        gate("cli: the user's own flags never run", argv == ["tar", "--help"],
             argv)
        with Patched(W, "_web_rows", rows_for({})):
            card = explain.answer("explain `frobnicate --xyz`", workspace_root=ws)
        gate("cli: an unallowed program abstains",
             card.abstained and card.reason, card.reason)

        # ---------------------------------------------------------- compare
        web = rows_for({
            "alpha": [row("Alpha docs", "Alpha is a fast tool with a licence MIT.")],
            "beta": [row("Beta docs", "Beta is a slow tool without a licence.")],
        })
        with Patched(W, "_web_rows", web):
            card = explain.answer("compare alpha vs beta", workspace_root=ws)
        text = card.render()
        gate("compare: both sides are retrieved in one request",
             len(web.calls) == 2, web.calls)
        gate("compare: the table carries both sides' quotes",
             "| Attribute |" in text and "fast" in text and "slow" in text, text)
        gate("compare: every cell is cited", "[1]" in text or "[2]" in text)
        with Patched(W, "_web_rows", rows_for({})):
            card = explain.answer("compare alpha vs beta", workspace_root=ws)
        gate("compare: no evidence abstains", card.abstained and card.reason)

        # ---------------------------------------------------------- concept
        with Patched(W, "_web_rows", rows_for({"widget": [row(
                "Widget - Wikipedia", "A widget is a thing that does work.")]})):
            card = explain.answer("explain what a widget is", workspace_root=ws)
        text = card.render()
        gate("concept: the definition is quoted",
             "A widget is a thing that does work." in text, text)
        gate("concept: answer_plan checked the lead when present",
             "answer_plan" not in card.trace
             or card.trace["answer_plan"].get("status") in ("keep", "replace", "abstain"))
        with Patched(W, "_web_rows", rows_for({})):
            card = explain.answer("explain what a widget is", workspace_root=ws)
        gate("concept: unreachable web is an abstention with a reason",
             card.abstained and "no web results" in (card.reason or ""),
             card.reason)

        # ---------------------------------------------------------- copy gate
        card = C.Card(title="Gate", kind="test")
        card.remember("the evidence says this")
        card.add("Rows", [C.Row("the evidence says this"),
                          C.Row("an invented claim")])
        card.finalize()
        text = card.render()
        gate("copy gate: unsupported rows are dropped",
             "the evidence says this" in text and "an invented claim" not in text,
             text)
        gate("copy gate: the drop is recorded",
             card.trace.get("dropped") == ["an invented claim"], card.trace)

        # ---------------------------------------------------------- optional pieces
        span = C._choose_span("alpha beta gamma",
                              ["alpha", "beta", "gamma"],
                              lambda s: 1.0 if s == "beta" else 0.0)
        gate("spanselect: a chosen span is always a slice of the source",
             span in ("alpha", "beta", "gamma"), span)
        gate("web_fetch: the web layer resolves when the product has it",
             C._web_fetch() is not None)

        # ---------------------------------------------------------- determinism
        a = explain.answer("outline %s" % demo, workspace_root=ws).render()
        b = explain.answer("outline %s" % demo, workspace_root=ws).render()
        gate("determinism: the same request renders the same card", a == b)
        empty = explain.answer("   ", workspace_root=ws)
        gate("empty request abstains", empty.abstained and empty.reason)
    finally:
        shutil.rmtree(ws, ignore_errors=True)

    print()
    if FAILS:
        print("%d gate(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all explanation gates passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
