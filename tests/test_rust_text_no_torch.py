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


def test_looks_reading_loop_loads_no_torch():
    _fresh(
        "from organ.internal import looks\n"
        "text = ' '.join(f'Sentence number {i} says the code is {i * 7} today.' for i in range(60))\n"
        "stub = lambda q, texts: [float(len(t) % 17) for t in texts]\n"
        "found = looks.look('what is the code today?', text, scorer=stub, meaning=None)\n"
        "assert found and found[0].text in text\n")
    _fresh("from organ.internal import carry, when  # noqa: F401\n")


def test_next_step_serving_api_loads_no_torch():
    # loop_planner (not ported here) still imports torch when REBAR_GRAPH_PLANNER=1
    _fresh("from organ.internal import next_step\n"
           "assert next_step.Ranker and next_step.load\n")


def test_turn_intent_loads_no_torch():
    _fresh("import os\n"
           "os.environ['REBAR_TURN_INTENT_MODEL'] = '/nonexistent/pair_encoder'\n"
           "from organ import turn_intent\n"
           "try:\n"
           "    turn_intent._score_descriptions('x', ['y'])\n"
           "except Exception: pass\n"
           "else: raise SystemExit('a missing model must be an error')\n")


def test_claim_judge_scores_without_torch():
    # with the export present the judge runs; without it, score_batch returns []. Neither
    # path may load torch or transformers.
    _fresh("from organ import claim_nli\n"
           "rows = claim_nli.score_batch([('The sky is blue.', 'The sky is blue.')])\n"
           "assert isinstance(rows, list)\n")


def test_loop_planner_loads_no_torch():
    _fresh("from organ.graph import loop_planner  # noqa: F401\n"
           "from organ.internal import next_step  # noqa: F401\n")
