"""Does reading in many small looks find a fact anywhere in a long text, and how fast?

Facts are planted at varied depths in real tool-conversation text (ToolACE, Apache-2.0),
with look-alike facts around them and questions that use different words.
"""
from __future__ import annotations

import random
import sys
import time

from organ.internal.looks import cross_encoder, look, sentences
from training.decision import toolace

FACTS = [
    ("The spare key to the {a} is under the {b}.", "Where can I find the extra key for the {a}?"),
    ("{p}'s dentist is Dr. {q}.", "Who looks after {p}'s teeth?"),
    ("The {a} wifi password is {code}.", "What do I type to get online at the {a}?"),
    ("{p} can't eat {c}.", "Which food should I avoid when cooking for {p}?"),
    ("The {a} insurance runs out on {d}.", "When does the cover for the {a} expire?"),
    ("We parked on level {n} of the {a} garage.", "Which floor did we leave the car on at the {a}?"),
    ("{p} owes me {n} euros for the {a} tickets.", "How much is {p} supposed to pay me back?"),
    ("The {a} meeting moved to {d}.", "What is the new date for the {a} get-together?"),
]
A = ["shed", "office", "cabin", "studio", "library", "garage", "clinic", "boat"]
B = ["blue flowerpot", "doormat", "third brick", "bird feeder", "loose tile"]
P = ["Marta", "Joao", "Priya", "Sam", "Olga", "Ken", "Lucia", "Tariq"]
Q = ["Weber", "Okafor", "Silva", "Novak", "Haddad"]
C = ["peanuts", "shellfish", "gluten", "eggs", "soy"]
D = ["3 May", "19 June", "7 August", "22 October", "1 December"]


def make(rng: random.Random, filler: list[str], size: int):
    values = lambda: {"a": rng.choice(A), "b": rng.choice(B), "p": rng.choice(P),
                      "q": rng.choice(Q), "c": rng.choice(C), "d": rng.choice(D),
                      "n": rng.randint(2, 90), "code": f"{rng.choice(A)}{rng.randint(100, 999)}"}
    fact, question = rng.choice(FACTS)
    keep = values()
    gold, asked = fact.format(**keep), question.format(**keep)
    lines, length = [], 0
    while length < size:
        line = rng.choice(filler)
        if rng.random() < 0.03:  # same kind of fact about someone or something else
            other = values()
            while other["a"] == keep["a"] or other["p"] == keep["p"]:
                other = values()
            line = fact.format(**other)
        lines.append(line)
        length += len(line) + 1
    lines.insert(rng.randrange(len(lines)), gold)
    return "\n".join(lines), asked, gold


def main() -> None:
    rng = random.Random(3)
    filler = [s.strip() for _, turns in toolace.conversations(False)[:600] for t in turns
              if t["from"] == "user" for _, s in sentences(t["value"]) if 20 < len(s) < 160]
    cross_encoder("warm", ["up"])
    print(f"{'text size':>10} {'one look':>9} {'many looks':>11} {'top 3':>6} {'sec/question':>13}")
    for size in [int(x) for x in sys.argv[1:]] or (2_000, 8_000, 32_000, 128_000, 512_000):
        first = right = near = 0
        spent = 0.0
        count = 15 if size > 8_000 else 40
        for _ in range(count):
            text, asked, gold = make(rng, filler, size)
            first += gold in text[:1600]  # what one 384-token look holds
            look("warm up", text)  # the text is embedded once, when it arrives
            began = time.time()
            got = look(asked, text)
            spent += time.time() - began
            right += got[0].text == gold
            near += any(f.text == gold for f in got)
        print(f"{size:>10} {first / count:>9.2f} {right / count:>11.2f} {near / count:>6.2f} "
              f"{spent / count:>13.2f}", flush=True)


if __name__ == "__main__":
    main()
