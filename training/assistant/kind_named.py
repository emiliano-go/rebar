"""A text that is wanted and only named: "a farewell note for our caretaker", beside the same papers as
things to keep: "farewell card, 3 euros". Dory lists the parts, code joins them.

  python -m training.assistant.kind_named PARTS.json ROWS.jsonl     (server on 127.0.0.1:8080)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import sys
from pathlib import Path

from training.assistant.kind_phrases import chat

PARTS = {
    "text": ["genres of short creative writing, one to three words each, such as limerick",
             "genres of personal writing for family and friends, by their name, such as wedding speech or postcard text",
             "genres of office and business writing, by their name, such as cover letter or meeting invitation",
             "genres of public writing, by their name, such as press release or shop notice",
             "types of e-mail or message, each named with the word message, note, mail, text or letter, such as welcome message"],
    "who": ["people somebody may write to, with the, my or our, two to four words each, such as our bus driver", "first names, sometimes with aunt, doctor or coach before them"],
    "topic": ["everyday things and events somebody may write about, two to six words each, such as a cat who hates rain",
              "matters to be told or asked in a message, two to six words each, such as the delayed parcel"],
    "paper": ["paper things that are bought or posted, one to three words each, such as birthday card"],
}
ENDS = ("{n} euros", "${n}", "posted today", "due {d}", "bought {d}", "x{m}", "arrived {d}", "to pick up {d}", "{n}.50")
DAYS = "monday tuesday wednesday thursday friday saturday sunday tomorrow yesterday".split()


def main() -> None:
    file, rows = Path(sys.argv[1]), Path(sys.argv[2])
    todo = [(k, "List 25 different %s. One per line, nothing else." % w) for k, all_ in PARTS.items() for w in all_ for _ in range(3)]
    got: dict[str, list[str]] = {}
    with cf.ThreadPoolExecutor(2) as pool:
        for (k, _), lines in zip(todo, pool.map(lambda j: chat(j[1], 260), todo)):
            got.setdefault(k, []).extend(x.lower().rstrip(". ") for x in lines if len(x.split()) <= 7)
    got = {k: list(dict.fromkeys(v)) for k, v in got.items()}
    # Dory also lists what such a text would say ("glad we met"): each is read again on its own
    told = 'Is "%s" the name of a kind of written text, like "recipe", "welcome message" or "press release"? Answer yes or no.'
    with cf.ThreadPoolExecutor(2) as pool:
        yes = list(pool.map(lambda x: chat(told % x, 4), got["text"]))
    got["text"] = [x for x, y in zip(got["text"], yes) if y and y[0].lower().startswith("yes")]
    file.write_text(json.dumps(got, indent=0, ensure_ascii=False))
    rng, write, change = random.Random(8), [], []
    for _ in range(300):
        text = rng.choice(got["text"])
        head = rng.choice(["", "", ("an " if text[0] in "aeiou" else "a "), ("an " if text[0] in "aeiou" else "a "), "short ", "a short ", "two lines, "])
        tail = rng.choice([" for %s" % rng.choice(got["who"]), " to %s" % rng.choice(got["who"]), " about %s" % rng.choice(got["topic"]),
                           " for %s about %s" % (rng.choice(got["who"]), rng.choice(got["topic"]))])
        write.append(head + text + tail)
    for _ in range(170):
        end = rng.choice(ENDS).format(n=rng.randint(2, 60), m=rng.randint(2, 9), d=rng.choice(DAYS))
        change.append("%s%s%s %s" % (rng.choice(got["paper"]), rng.choice(["", " for %s" % rng.choice(got["who"])]), rng.choice([",", ""]), end))
    with rows.open("w") as sink:
        for kind, lines in (("write", write), ("change", change)):
            sink.write(json.dumps({"kind": kind, "about": "named", "lines": list(dict.fromkeys(lines))}, ensure_ascii=False) + "\n")
    print("== NAMED", {k: len(v) for k, v in got.items()}, flush=True)


if __name__ == "__main__":
    main()
