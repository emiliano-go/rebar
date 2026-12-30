"""An instruction and the text it is about: "make this shorter: <their sentence>", "note: <the same sentence>".

Dory writes the instructions and the sentences apart; code joins them, so the same sentence stands under
several kinds and only the instruction tells which one is meant.

  python -m training.assistant.kind_wrapped PARTS.json ROWS.jsonl     (server on 127.0.0.1:8080)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import sys
from pathlib import Path

from training.assistant.kind_phrases import chat

INSTRUCTIONS = {
    "write": ["ask to change the tone of the sentence that follows, for example warmer, firmer, more official or less rude",
              "ask to correct the language of the sentence that follows", "ask to make the text that follows shorter or simpler",
              "ask to turn the rough words that follow into a proper message", "ask how the sentence that follows could be said better"],
    "change": ["tell an assistant to store the next words, whatever they are. Say only the telling, using varied verbs of noting, keeping, "
               "storing, logging or remembering, and never say what the thing is", "tell an assistant that the next words belong in the "
               "person's notes, diary or list. Never say what the words are"],
    "lookup": ["announce that a question comes next, without saying what it is about", "tell an assistant to search online for the next words, "
               "whatever they are. Never say what they are"],
}
TEXTS = {
    "said": ["a sentence somebody would send to a colleague, neighbour, friend or company, blunt, long-winded or badly spelt",
             "a sentence somebody would say to a relative, with a complaint, an excuse or a refusal"],
    "fact": ["a small fact, event, price or date of somebody's daily life, stated plainly", "a rough jotting of a plan or errand in three to nine words"],
    "question": ["a general knowledge or how-to question"],
}
# each instruction read again on its own: Dory likes to write the thing itself ("buy milk:")
MEANS = {"write": "to reword, correct, shorten or compose a text", "change": "to store or note down whatever comes after it",
         "lookup": "to answer or search whatever comes after it"}
UNDER = {"write": ("said", "said", "fact"), "change": ("fact", "fact", "said"), "lookup": ("question",)}
ROWS = {"write": 420, "change": 260, "lookup": 90}


def main() -> None:
    parts, rows = Path(sys.argv[1]), Path(sys.argv[2])
    todo = [(k, "Write 16 different short beginnings of a message, two to nine words each, that %s. Each ends with a colon and nothing after "
             "it: do not write what follows." % w) for k, all_ in INSTRUCTIONS.items() for w in all_ for _ in range(5 if k != "write" else 3)]
    todo += [(k, "Write 14 lines. Each line is %s. Only the text itself, no introduction." % w) for k, all_ in TEXTS.items() for w in all_ for _ in range(4)]
    with cf.ThreadPoolExecutor(2) as pool:
        got: dict[str, list[str]] = {}
        for (k, _), lines in zip(todo, pool.map(lambda j: chat(j[1], 420), todo)):
            got.setdefault(k, []).extend(lines)
    got = {k: list(dict.fromkeys(x.strip() for x in v if (k in TEXTS) != x.strip().endswith(":"))) for k, v in got.items()}
    for k, means in MEANS.items():
        told = 'Somebody types "%s" to an assistant and then some other words. Does the first part by itself, naming no thing, errand or event, ask the assistant ' + means + "? Answer yes or no."
        with cf.ThreadPoolExecutor(2) as pool:
            yes = list(pool.map(lambda x: chat(told % x, 4), got[k]))
        got[k] = [x for x, y in zip(got[k], yes) if y and y[0].lower().startswith("yes")]
    parts.write_text(json.dumps(got, indent=0, ensure_ascii=False))
    rng = random.Random(6)
    with rows.open("w") as sink:
        for kind, many in ROWS.items():
            lines = ["%s %s" % (rng.choice(got[kind]), rng.choice(got[rng.choice(UNDER[kind])])) for _ in range(many)]
            sink.write(json.dumps({"kind": kind, "about": "wrapped", "lines": list(dict.fromkeys(lines))}, ensure_ascii=False) + "\n")
    print("== WRAPPED", {k: len(v) for k, v in got.items()}, flush=True)


if __name__ == "__main__":
    main()
