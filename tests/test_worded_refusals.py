"""Sentences a person reads in result dicts come from the wording file.

Walks the edited modules with ast: a "detail" or "note" value that is a plain
sentence (a string with a space, or a % / + / f-string built from one) is a
refusal written in code, which core_py/attest.py cannot trace. EXCEPTIONS lists
the ones left on purpose, by file and the first words of the sentence.
"""
import ast
import os

import pytest

from core_py import voice_lines

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FILES = [
    "core_py/code_turn.py", "core_py/fallback.py", "core_py/handle_core.py",
    "core_py/handle_gates.py", "core_py/registry_api.py", "core_py/explain_route.py",
    "core_py/handle_exec_parts/query.py", "core_py/handle_exec_parts/definition.py",
    "core_py/handle_exec_parts/create.py", "core_py/handle_exec_parts/route.py",
    "organ/claim_verify.py", "organ/web_research.py",
]

# Left in code on purpose: (file, first words of the sentence) -> why.
EXCEPTIONS = {
    ("core_py/handle_gates.py", "no web"): "slot holds an earlier question, not this turn's words; not yet attested",
    ("core_py/registry_api.py", "no web"): "same as handle_gates: earlier question in a slot",
    ("core_py/handle_gates.py", "register a"): "keywords and nouns are derived from the ask, not copied; not attested",
    ("core_py/handle_gates.py", "remove the"): "tool name is cleaned from the ask; not attested",
    ("core_py/handle_gates.py", "no tool"): "tool name is cleaned from the ask; not attested",
    ("core_py/registry_api.py", "no tool"): "tool name is cleaned from the ask; not attested",
    ("core_py/handle_gates.py", "I already"): "value read back from a record; to be moved with its day",
    ("core_py/handle_gates.py", "documents say:"): "document text; the document wording is not yet a slot",
    ("core_py/definition.py", "documents say:"): "document text; the document wording is not yet a slot",
    ("core_py/handle_exec_parts/definition.py", "documents say:"): "document text; the document wording is not yet a slot",
    ("core_py/registry_api.py", "document context"): "numbers and profile name in one sentence; to move with a slot",
    ("core_py/registry_api.py", "records and"): "shows a data folder path; left until paths have a wording",
    ("core_py/registry_api.py", "a tool"): "developer-facing spec error; 'tool' is a forbidden word in wording",
    ("core_py/registry_api.py", "the %s"): "names a locked tool; not yet attested",
    ("core_py/explain_route.py", "no file"): "explain_route not yet moved",
    ("core_py/explain_route.py", "copy-based explanation:"): "explain_route not yet moved",
    ("core_py/explain_route.py", "documentary explanation:"): "explain_route not yet moved",
    ("core_py/handle_exec_parts/query.py", "%s holds"): "not yet moved",
    ("core_py/handle_exec_parts/definition.py", "documents say:"): "not yet moved",
    ("core_py/handle_exec_parts/definition.py", "that record"): "not yet moved",
    ("core_py/handle_exec_parts/create.py", "%s has"): "not yet moved",
    ("core_py/handle_exec_parts/create.py", "%s is"): "not yet moved",
    ("core_py/handle_exec_parts/create.py", "'%s' is"): "not yet moved",
    ("core_py/handle_exec_parts/route.py", "%s is"): "not yet moved",
    ("core_py/handle_exec_parts/route.py", "%s %s"): "not yet moved",
    ("core_py/handle_exec_parts/route.py", "a %s"): "not yet moved",
    ("core_py/handle_exec_parts/route.py", "%s cannot"): "not yet moved",
    ("organ/claim_verify.py", "%s verified"): "not yet moved",
    ("organ/web_research.py", "Source #"): "source numbers in the sentence; not yet moved",
    ("organ/web_research.py", "Cannot compare"): "not yet moved",
    ("organ/web_research.py", "Web research"): "exception text is interpolated; left",
}


def _leading_text(node):
    """The sentence text at the start of a value, or None when it is not one."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
        return ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)):
        return _leading_text(node.left)
    return None


def _written_in_code(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant) and key.value in ("detail", "note")):
                continue
            text = _leading_text(value)
            if text is not None and " " in text.strip():
                found.append((node.lineno, text.strip()))
    return found


def test_result_sentences_come_from_wording_file():
    problems = []
    for path in FILES:
        for lineno, text in _written_in_code(path):
            words = " ".join(text.split()[:2])
            if (path, words) in EXCEPTIONS:
                continue
            problems.append("%s:%d %r" % (path, lineno, text[:60]))
    assert problems == []


def test_wording_file_is_clean():
    assert voice_lines.check() == []
