"""Copy-based explanation: four deterministic recipes, every claim cited.

``answer`` dispatches one request to the recipe its words call for:

* ``error``   - a traceback, crash or pasted error signature;
* ``compare`` - A vs B, or "the difference between A and B";
* ``code``    - a local file, symbol or class (or a class-like keyword);
* ``cli``     - a command or flag;
* ``concept`` - anything else, answered from the web layer.

The recipes live beside this facade: ``explain_card`` (the card model and
copy gate), ``explain_code``, ``explain_error`` and ``explain_web``. Every
quoted fact is checked against its evidence before a card renders, and a
recipe that has no evidence abstains with the reason instead of writing
prose. The optional integrations are reused where the process has them:
``answer_plan`` checks the lead claim, ``spanselect`` chooses a window, and
``web_fetch`` is the only web path.
"""
from __future__ import annotations

from core_py.voice_lines import say

import os
import re
import sys

try:
    from .explain_card import Card, HELP_SAFE, _ERR_CUES, _file_token, _read_text
    from .explain_code import _code_card, _definition_rows, _symbol_hint
    from .explain_error import _error_card
    from .explain_web import (
        _cli_card, _command_text, _compare_card, _compare_sides, _concept_card)
except ImportError:  # flat: organ/ on sys.path
    from explain_card import Card, HELP_SAFE, _ERR_CUES, _file_token, _read_text
    from explain_code import _code_card, _definition_rows, _symbol_hint
    from explain_error import _error_card
    from explain_web import (
        _cli_card, _command_text, _compare_card, _compare_sides, _concept_card)

__all__ = ["Card", "answer"]


def code_target(text, workspace_root=None):
    """The local code file a request names, or "" - a cheap precheck.

    The engine uses this to decide whether the explanation lane can answer a
    turn before routing it; it resolves a path but builds no card.
    """
    _token, path = _file_token(str(text or ""),
                               workspace_root or os.getcwd())
    return path or ""


def answer(text, workspace_root=None, web=False):
    """Explain one request with the recipe its words call for.

    Deterministic dispatch: an error signature, a comparison, a code path,
    a command, then a general concept lookup. ``workspace_root`` confines
    local file search; it defaults to the current directory.
    """
    text = str(text or "").strip()
    root = workspace_root or os.getcwd()
    if not text:
        card = Card(title=say(None, "explain.explain"), kind="none")
        card.abstained = True
        card.reason = say(None, "explain.empty_request")
        return card
    if _ERR_CUES.search(text):
        return _error_card(text, root)
    token, path = _file_token(text, root)
    # a named file can be the trace itself ("logs/stack-trace.txt - explain
    # this error"): its content decides, not only the prompt's words
    if path and (re.search(r"\b(?:error|traceback|crash|exception|stack)\b",
                            text, re.I) or _ERR_CUES.search(_read_text(path))):
        return _error_card(text, root)
    if _compare_sides(text) and not path:
        return _compare_card(text, root, web=web)
    # a bare symbol that the workspace really defines is code, not a concept
    hint = _symbol_hint(text, "")
    if hint and _definition_rows(hint, root, limit=1):
        return _code_card(text, root)
    if path or re.search(r"\b(?:def|class|fn|struct|symbol|function|method)\b",
                         text, re.I):
        return _code_card(text, root)
    command = _command_text(text)
    if command and (len(command.split()) > 1 or command.split()[0] in HELP_SAFE):
        return _cli_card(text, root, web=web)
    if web:
        return _concept_card(text)
    card = Card(title=say(None, "explain.explain"), kind="none")
    card.abstained = True
    card.reason = say(None, "explain.no_local_evidence_and_web_lookup_is")
    return card


# ------------------------------------------------------------------ self-test

def _self_test():
    """A small gate over the recipes: every quoted fact is in the evidence."""
    import tempfile
    root = tempfile.mkdtemp(prefix="explain_selftest_")
    code = os.path.join(root, "demo.py")
    with open(code, "w", encoding="utf-8") as fh:
        fh.write('"""Demo module."""\n\n\ndef add(a, b):\n'
                 '    """Return the sum of a and b."""\n    return a + b\n')
    card = _code_card("what does add do in %s" % code, root)
    text = card.render()
    assert not card.abstained and "def add(a, b):" in text, text
    assert "Return the sum of a and b." in text, text
    return card


if __name__ == "__main__":  # a direct run is the smallest smoke test
    print(_self_test().render())
