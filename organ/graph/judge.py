"""The decision head's question: does this answer fulfil the request?

Scores from models that are already loaded (does the sentence answer the question, does the reader
find the answer in it, is it near in meaning) plus what code can see (are the names asked about
there, is the kind of thing asked for there), weighed by a small network fitted on labelled
answers (training/decision/judge_train.py). Nothing is generated.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from organ.graph.context import names
from organ.graph.heads import Decision, GraphView

WEIGHTS = Path(__file__).with_name("judge.json")
_QUOTE = re.compile(r"“(.+?)”", re.DOTALL)
_WORD = re.compile(r"\w{3,}")
_ASKING = frozenset("what which who whom whose when where why how many much does did the and are was were for "
                    "with that this from have has its his her their".split())


def quotes(text: str) -> list[str]:
    """The quoted source sentences of a reply."""
    return [q.strip() for q in _QUOTE.findall(text or "") if q.strip()]


def _stems(text: str) -> set[str]:
    return {w[:5] for w in _WORD.findall(text.lower()) if w not in _ASKING}


def features(question: str, answer: str, source: str = "") -> list[float]:
    """`answer`: the quoted sentences joined. `source`: the reply around them (titles, file names)."""
    from organ.grounded import concept
    from organ.grounded.choose import wanted
    from organ.grounded.engine import _models

    reader, ranker, verifier = _models()
    flat = answer.replace("\n", " ")
    found = reader.answer(question, [flat])[0]
    asked = [n.lower().removeprefix("the ") for n in names(question)]
    around = (flat + " " + source).lower()
    words = _stems(question)
    near = float(concept.embed("multi", [flat])[0] @ concept.embed("multi", [question], query=True)[0])
    return [max(min(float(verifier(question, [flat])[0]), 8.0), -8.0) / 4,
            min(found.margin, 12.0) / 4 if found is not None else -0.5,
            max(min(float(ranker(question, [flat])[0]), 8.0), -12.0) / 4,
            (near - 0.8) * 10,
            sum(n in around for n in asked) / len(asked) if asked else 1.0,
            float(bool(asked)),
            len(words & _stems(flat)) / len(words) if words else 0.0,
            wanted(question, flat),
            min(len(flat), 600) / 300]


@lru_cache(maxsize=1)
def _weights() -> dict:
    if not WEIGHTS.exists():
        raise FileNotFoundError("decision head weights missing: %s (python -m training.decision.judge_train)" % WEIGHTS)
    return json.loads(WEIGHTS.read_text())


def score(x, w: dict) -> float:
    """Probability the answer fulfils the request: one hidden layer."""
    hidden = np.tanh(np.asarray(w["w1"]) @ np.asarray(x) + np.asarray(w["b1"]))
    return 1 / (1 + math.exp(-float(np.asarray(w["w2"]) @ hidden + w["b2"])))


def judge(question: str, reply: str) -> float | None:
    """None when the reply quotes nothing: a record, a sum or a confirmation is code's own."""
    found = quotes(reply)
    if not found:
        return None
    return score(features(question, " ".join(found), _QUOTE.sub(" ", reply)), _weights())


class LearnedHead:
    """finish when the answer is likely right, repair when likely wrong, else keep it and go on."""

    def __init__(self, judge_fn=judge, finish: float | None = None, repair: float | None = None) -> None:
        self.judge = judge_fn
        self.finish = _weights()["finish"] if finish is None else finish
        self.repair = _weights()["repair"] if repair is None else repair

    def decide(self, view: GraphView) -> Decision:
        p = self.judge(view.request, str(view.observations[-1]["text"]))
        if p is None:
            return Decision("finish", reason="computed or recorded, not quoted")
        action = "finish" if p >= self.finish else "repair" if p < self.repair else "continue"
        return Decision(action, reason="fulfils the request: %.2f" % p)
