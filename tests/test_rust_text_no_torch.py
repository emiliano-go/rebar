"""Serving modules that were ported to the Rust encoder must not load torch or transformers."""
import subprocess
import sys

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _fresh(code: str) -> None:
    script = "import sys\n" + code + (
        "\nbad = [m for m in ('torch', 'transformers', 'sentence_transformers') if m in sys.modules]\n"
        "assert not bad, bad\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          cwd=str(ROOT), timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


def test_qa_loader_has_no_torch_path():
    _fresh(
        "from model.qa import QAError, load_qa\n"
        "try:\n"
        "    load_qa('deepset/roberta-base-squad2')\n"
        "except QAError as error:\n"
        "    assert error.reason in ('not_cached',), error.reason\n"
        "try:\n"
        "    load_qa('bert-base-uncased/other')\n"
        "except QAError as error:\n"
        "    assert error.reason == 'not_rust', error.reason\n")
