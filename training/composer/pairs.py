"""What rebar's generative head learns from: request -> two different bodies, by Dory.

The head (T5) stands beside the composer and is used for generative tasks only: it never tells a fact, a
record or a sum. It samples, so it learns more than one good answer to a request.

The spec below was fixed on 30 Dec 2026 before any exam or training. It names what the task is made of
and gives every combination the same share; it is not changed because of what a model gets wrong.

  python -m training.composer.pairs OUT.jsonl     (server on 127.0.0.1:8080; goes on where it stopped)
"""
from __future__ import annotations

import concurrent.futures as cf
import itertools
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

FORMS = {"verb": "starts with a verb and is one plain sentence", "polite": "is a polite question that asks for the text",
         "named": "only names the kind of text, who it is for and what it says, without any verb of asking",
         "loose": "is typed fast, lowercase, in fragments"}
SETTINGS = ("home and neighbours", "family", "friends", "work and colleagues", "customers and shops", "school and courses",
            "clubs and hobbies", "travel and bookings", "repairs and services", "celebrations")
POINTS = {1: "one point", 2: "two points", 3: "three points"}
DETAILS = {"none": "with no number, date or name in it", "some": "with one name and one number, day or time in it",
           "many": "with a name, a day, a time and an amount in it"}
REWORD = {"warmer": "warmer and kinder", "firmer": "firmer but still correct", "formal": "formal", "plain": "plain and simple",
          "shorter": "much shorter, keeping every fact", "expand": "written out as full sentences, from rough jotted words"}
RULE = ("Both texts are written to the person who will read them, the way a thoughtful, articulate person talks: warm, natural, flowing "
        "sentences, never stiff and never a copy of the request. They differ clearly from each other in wording and build. Courtesy is welcome; "
        "a new fact, reason, name, date, amount or promise is not, and nothing asked for is missing. No greeting line, no signature.")
SYSTEM = "You write training examples. Follow the format exactly. Everyday, varied, realistic; British or American English."


def cells() -> list[tuple[str, dict]]:
    out = []
    for form, setting, points, details in itertools.product(FORMS, SETTINGS, POINTS, DETAILS):
        out.append(("Write 6 examples. In each, a person asks an assistant to write a message or short text for them (setting: %s). The request "
                    "%s, and gives %s to be said, %s. Then two finished texts. %s\nEach example on one line, exactly:\nREQUEST: ... || TEXT: ... || OTHER: ..."
                    % (setting, FORMS[form], POINTS[points], DETAILS[details], RULE),
                    {"op": "compose", "form": form, "setting": setting, "points": points, "details": details}))
    for how, setting, details in itertools.product(REWORD, SETTINGS, DETAILS):
        out.append(("Write 6 examples. In each, a person has a short text of their own (setting: %s), %s, and wants it %s. Give the original, "
                    "then two new versions that mean exactly the same, sound natural and well spoken, and differ clearly from each other. No new "
                    "fact, name, reason or number, and none lost.\nEach example on one line, exactly:\nREQUEST: ... || TEXT: ... || OTHER: ...\n"
                    "REQUEST holds only the original, TEXT and OTHER only the new versions."
                    % (setting, DETAILS[details], REWORD[how]), {"op": how, "setting": setting, "details": details}))
    random.Random(0).shuffle(out)       # whenever it stops, every combination has had its share
    return out


def ask(user: str) -> list[list[str]]:
    body = {"temperature": 0.9, "max_tokens": 1300, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    request = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        text = json.load(answer)["choices"][0]["message"].get("content") or ""
    rows = re.findall(r"REQUEST:\s*(.+?)\s*\|\|\s*TEXT:\s*(.+?)\s*\|\|\s*OTHER:\s*([^\n|]+)", text)
    return [[x.strip() for x in row] for row in rows]


def main() -> None:
    out, todo = Path(sys.argv[1]), cells()
    done = len(out.read_text().splitlines()) if out.exists() else 0
    with cf.ThreadPoolExecutor(2) as pool, out.open("a") as sink:
        for (_, cell), pairs in zip(todo[done:], pool.map(lambda c: ask(c[0]), todo[done:])):
            sink.write(json.dumps({**cell, "pairs": pairs}, ensure_ascii=False) + "\n")
            sink.flush()
    print("== DONE", len(todo), flush=True)


if __name__ == "__main__":
    main()
