"""Changed values and two-step facts in long text: plain looks against carried state."""
from __future__ import annotations

import random
import sys
import time

from organ.internal.carry import carry
from organ.internal.looks import look, sentences
from training.decision import toolace

P = ["Marta", "Joao", "Priya", "Sam", "Olga", "Ken", "Lucia", "Tariq", "Nadia", "Bruno"]
UPDATES = [("{p} has desk number {a}.", "{p} moved to desk number {b}.", "Which desk does {p} have?"),
           ("{p}'s phone extension is {a}.", "{p}'s extension changed to {b}.",
            "What extension should I dial for {p}?"),
           ("The {p} project is due on day {a}.", "The {p} project deadline slipped to day {b}.",
            "When is the {p} project due?"),
           ("{p} pays {a} euros for parking.", "From now on {p} pays {b} euros for parking.",
            "How much is parking for {p}?")]
HOPS = [("{p}'s manager is {m}.", "{m} sits in room {a}.", "Which room does {p}'s manager sit in?"),
        ("{p} rents a flat from {m}.", "{m} can be reached on extension {a}.",
         "How do I reach {p}'s landlord?"),
        ("{p}'s dentist is Dr. {m}.", "Dr. {m} works on floor {a}.",
         "Which floor is {p}'s dentist on?")]


def put(rng: random.Random, filler: list[str], size: int, first: str, second: str) -> str:
    lines, length = [], 0
    while length < size:
        lines.append(rng.choice(filler))
        length += len(lines[-1]) + 1
    a, b = sorted(rng.sample(range(len(lines)), 2))
    lines.insert(b, second)
    lines.insert(a, first)
    return "\n".join(lines)


def main() -> None:
    rng = random.Random(4)
    filler = [s.strip() for _, turns in toolace.conversations(False)[:600] for t in turns
              if t["from"] == "user" for _, s in sentences(t["value"]) if 20 < len(s) < 160]
    for label, bank in (("value changed later", UPDATES), ("two facts apart", HOPS)):
        for size in [int(x) for x in sys.argv[1:]] or (4_000, 32_000):
            plain = carried = 0
            spent = 0.0
            count = 30 if size <= 4_000 else 10
            for _ in range(count):
                first, second, question = rng.choice(bank)
                p, m = rng.sample(P, 2)
                fill = dict(p=p, m=m, a=rng.randint(2, 40), b=rng.randint(41, 90))
                first, second, question = (x.format(**fill) for x in (first, second, question))
                text = put(rng, filler, size, first, second)
                plain += look(question, text)[0].text == second
                began = time.time()
                carried += carry(question, text).found.text == second
                spent += time.time() - began
            print(f"{label:20s} {size:>6} plain={plain / count:.2f} carried={carried / count:.2f} "
                  f"sec={spent / count:.2f}", flush=True)


if __name__ == "__main__":
    main()
