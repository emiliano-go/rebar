"""Two-step web questions through the big loop, where they are split.

    python eval/web_find/loop_eval.py OUT.json

The questions share no film or city with heldout.jsonl. Gold answers are regexes.
"""
import json
import re
import sys
import time

sys.path[:0] = [".", "tool_system"]

from core_py.registry_api import RegistryApiMixin
from loop_moves.web import web_answer
from organ.graph import big_loop
from organ.graph.judge import LearnedHead, judge

BORN = "In what year was the director of the film %s born?"
QUESTIONS = [
    (BORN % "Alien (1979)", r"\b1937\b"), (BORN % "Titanic (1997)", r"\b1954\b"),
    (BORN % "Psycho (1960)", r"\b1899\b"), (BORN % "Pulp Fiction (1994)", r"\b1963\b"),
    (BORN % "Seven Samurai (1954)", r"\b1910\b"), (BORN % "Amelie (2001)", r"\b1953\b"),
    ("What is the capital of the country where Porto is located?", r"Lisbon"),
    ("What is the capital of the country where Kyoto is located?", r"Tokyo"),
    ("What is the capital of the country where Mombasa is located?", r"Nairobi"),
    ("What is the capital of the country where Cusco is located?", r"\bLima\b"),
    ("What is the official language of the country where Salvador is located?", r"Portuguese"),
    ("What is the official language of the country where Salzburg is located?", r"German"),
]


def main():
    rows = []
    move = big_loop.Move("web", lambda part, state: web_answer(part))
    for question, gold in QUESTIONS:
        start = time.time()
        got = big_loop.run(question, [move], head=LearnedHead(judge),
                           value_of=lambda q, text: RegistryApiMixin.answer_value(None, q, text))
        verdict = "declined" if got.status != "done" else "right" if re.search(gold, got.text) else "wrong"
        rows.append({"q": question, "verdict": verdict, "status": got.status, "reply": got.text[:400],
                     "parts": got.state.parts, "s": round(time.time() - start, 1)})
        with open(sys.argv[1], "w") as out:
            json.dump(rows, out, indent=1)
        print(verdict, rows[-1]["s"], question, flush=True)


if __name__ == "__main__":
    main()
