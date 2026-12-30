"""Sentences a person reads in result dicts come from the wording file.

Walks the edited modules with ast: a "detail" or "note" value that is a plain
sentence (a string with a space, or a % / + / f-string built from one) is a
refusal written in code, which core_py/attest.py cannot trace. EXCEPTIONS lists
the ones left on purpose, by file and the first words of the sentence.
"""
import ast
import os
from pathlib import Path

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
    ("core_py/handle_gates.py", "no web"): "the text is an earlier question, not this turn's words; attest cannot mark it",
    ("core_py/registry_api.py", "no web"): "the text is an earlier question, not this turn's words; attest cannot mark it",
    ("core_py/handle_gates.py", "register a"): "keywords and nouns are worked out from the ask, not copied from it",
    ("core_py/handle_gates.py", "remove the"): "the tool name is cleaned from the ask (lowercased, underscores); attest would be false",
    ("core_py/handle_gates.py", "no tool"): "the name is cleaned from the ask; attest would be false",
    ("core_py/registry_api.py", "no tool"): "the name is cleaned from the ask; attest would be false",
    ("core_py/handle_gates.py", "I already"): "the thing is cleaned from the ask; the value is a record, but the sentence mixes both",
    ("core_py/registry_api.py", "document context"): "the figures are the size of a profile file, computed by code",
    ("core_py/registry_api.py", "records and"): "a folder path on disk, shown as data, not a sentence",
    ("core_py/registry_api.py", "a tool"): "an argument error for API callers (MCP), not a person-facing sentence; 'tool' is a forbidden word",
    ("core_py/explain_route.py", "no file"): "tests/parity/expected.json compares this note",
    ("core_py/explain_route.py", "copy-based explanation:"): "organ/explain_test.py compares this note",
    ("core_py/handle_exec_parts/query.py", "no record"): "the dates are normalised by code from the ask; attest has no kind for that",
    ("core_py/handle_exec_parts/definition.py", "documents say:"): "the subject is cleaned from the ask; attest would be false",
    ("core_py/handle_exec_parts/definition.py", "that record"): "quotes a part of the ask that was cleaned; attest would be false",
    ("core_py/handle_exec_parts/create.py", "%s is"): "the topic is cleaned from the ask; attest would be false",
    ("core_py/handle_exec_parts/create.py", "'%s' is"): "tests/parity/expected.json and tool_system/compound_test.py compare this note",
    ("core_py/handle_exec_parts/route.py", "%s %s"): "the question is composed by call_gate.py, not by this module",
    ("organ/claim_verify.py", "%s verified"): "a source label set by code and shown as a tag, not a sentence",
    ("organ/web_research.py", "Source #"): "source numbers and page counts are computed, not attested; left for a later pass",
    ("organ/web_research.py", "Cannot compare"): "source numbers are computed, not attested; left for a later pass",
    ("organ/web_research.py", "Web research"): "the text of an exception is interpolated; exception texts stay as they are",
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


def test_only_the_entry_says_what_the_person_said():
    """An organ holds words that code has cut and cleaned. Declared as the person's own, they would
    pass the claims gate unread; left alone, the gate finds them in the message or refuses."""
    import os

    root, engine = Path(__file__).resolve().parents[1], Path(os.environ["REBAR_MCP_HOME"])
    files = [p for d in (root / "core_py", root / "organ", root / "tool_system", engine / "tools", engine / "rebar_mcp_server")
             for p in d.rglob("*.py") if not p.name.endswith("_test.py")]
    assert {p.name for p in files if 'read("asked"' in p.read_text()} == {"api_big_loop.py", "big_loop.py"}
