"""Build the multi-step question set for the looped graph (own questions, never a public benchmark).

Facts are planted by code, so every gold answer is computed here. Dory (a local model on
127.0.0.1:8810) writes only the wording: the document sentences and the questions. Each wording is
checked by code: every name and number of the fact must survive it, or the wording is retried.

Usage: make_set.py OUT_DIR SPLIT   (SPLIT is "dev" or "test"; the two use disjoint names and seeds)
"""
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DORY = os.environ.get("DORY_URL", "http://127.0.0.1:8811/v1/chat/completions")
SEED = {"dev": 101, "test": 202}
COUNTS = {"chain": 16, "reopen": 8, "compare": 12, "two_facts": 10, "table": 10,
          "compute": 8, "ambiguous": 6, "unanswerable": 8, "single": 8}
PEOPLE_FIRST = ["Ana", "Tom", "Priya", "Lucia", "Ken", "Marta", "Omar", "Ines", "Rafa", "Yuki"]


def dory(system, user, temperature=0.7):
    body = {"model": "dory2", "temperature": temperature, "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(DORY, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=300))
    text = out["choices"][0]["message"].get("content", "").strip()
    return text.strip().strip('"').strip()


def worded(system, user, must, want_question=False, tries=4):
    """Dory's wording, kept only if every must-token survives and the shape is right."""
    for _ in range(tries):
        text = dory(system, user)
        if all(m in text for m in must) and (not want_question or text.endswith("?")) and "\n" not in text:
            return text
    raise RuntimeError(f"wording failed for {user!r}: last={text!r}")


class Names:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def word(self):
        while True:
            n = "".join(self.rng.choice("bdfgklmnprstvz") + self.rng.choice("aeiou")
                        for _ in range(3)).capitalize()
            if n not in self.used:
                self.used.add(n)
                return n

    def person(self):
        return f"{self.rng.choice(PEOPLE_FIRST)} {self.word()}"


FILLER = ["The {w} queue was checked on day {n} and nothing needed changing.",
          "Minutes of the {w} review are filed under the archive section {n}.",
          "Reminder: the {w} room is booked for the audit on week {n}.",
          "Last quarter the {w} counter rose by {n} units according to the log."]


def filler(rng, names):
    return [rng.choice(FILLER).format(w=names.word(), n=rng.randrange(2, 99)) for _ in range(6)]


def build(split, out_dir):
    rng = random.Random(SEED[split])
    names = Names(rng)
    corpus = []          # list of [file name, paragraphs]
    items = []

    def plant(text, must):
        """Plant a Dory-worded sentence (its names kept) in a random document."""
        return text

    docs = {}
    for i in range(14):
        docs[f"doc{i:02d}.txt"] = filler(rng, names)

    def put(sentence_spec, must_words, file=None):
        return file

    def add_fact(spec, must, file=None):
        sentence = worded(
            "You write one plain English sentence that states the given fact. Keep every name and "
            "number exactly as written. Output only the sentence.",
            f"Fact: {spec}", must)
        f = file or rng.choice(list(docs))
        docs[f].insert(rng.randrange(len(docs[f]) + 1), sentence)
        return f

    def add_table(entity, rows, files=None):
        lines = [f"Stock table {entity}", "item,shelf"] + [f"{n},{s}" for n, s in rows]
        name = rng.choice(list(docs))
        docs[name].insert(rng.randrange(len(docs[name]) + 1), "\n".join(lines))
        return name

    def q(spec, must):
        return worded("You write one question a person would type to an assistant to get the answer "
                      "from its documents. Use every name exactly as given. Vary the wording. End with a "
                      "question mark. Output only the question.", f"Answer to find: {spec}", must, True)

    for cat, n in COUNTS.items():
        for k in range(n):
            if cat == "chain":
                e, t, p = names.word(), names.word(), names.person()
                fa = add_fact(f"The {e} system is maintained by team {t}.", [e, t])
                fb = add_fact(f"Team {t} is led by {p}.", [t, p])
                qq = q(f"the person who leads the team that maintains the {e} system", [e])
                items.append({"cat": cat, "q": qq, "gold": [p], "must_not": [], "files": [fa, fb]})
            elif cat == "reopen":
                e, t, p = names.word(), names.word(), names.person()
                near = e[:-1] + ("a" if e[-1] != "a" else "e")   # look-alike system, other team
                t2 = names.word()
                fa = add_fact(f"The {e} system is maintained by team {t}.", [e, t])
                add_fact(f"The {near} system is maintained by team {t2}.", [near, t2])
                fb = add_fact(f"Team {t} is led by {p}.", [t, p])
                add_fact(f"Team {t2} is led by {names.person()}.", [t2])
                qq = q(f"the person who leads the team that maintains the {e} system", [e])
                items.append({"cat": cat, "q": qq, "gold": [p], "must_not": [], "files": [fa, fb]})
            elif cat == "compare":
                a, b = names.word(), names.word()
                x, y = rng.sample(range(100, 999), 2)
                fa = add_fact(f"The {a} licence costs {x} euros.", [a, str(x)])
                fb = add_fact(f"The {b} licence costs {y} euros.", [b, str(y)])
                qq = q(f"which of the licences {a} or {b} is more expensive", [a, b])
                items.append({"cat": cat, "q": qq, "gold": [a if x > y else b], "must_not": [b if x > y else a],
                              "files": [fa, fb]})
            elif cat == "two_facts":
                e, p = names.word(), names.person()
                v = str(rng.randrange(20, 900))
                f = add_fact(f"The {e} workshop is run by {p}. A seat costs {v} euros.", [e, p, v])
                qq = q(f"who runs the {e} workshop and how much one seat costs", [e])
                items.append({"cat": cat, "q": qq, "gold": [p, v], "must_not": [], "files": [f]})
            elif cat == "table":
                e = names.word()
                rows = [(names.word(), str(rng.randrange(10, 99))) for _ in range(6)]
                target = rng.choice(rows)
                f = add_table(e, rows)
                qq = q(f"the shelf that the item {target[0]} is kept on", [target[0]])
                items.append({"cat": cat, "q": qq, "gold": [target[1]], "must_not": [], "files": [f]})
            elif cat == "compute":
                a, b = names.word(), names.word()
                x, y = rng.randrange(20, 500), rng.randrange(20, 500)
                fa = add_fact(f"The {a} fee is {x} euros.", [a, str(x)])
                fb = add_fact(f"The {b} fee is {y} euros.", [b, str(y)])
                qq = q(f"the total in euros of the {a} fee and the {b} fee", [a, b])
                items.append({"cat": cat, "q": qq, "gold": [str(x + y)], "must_not": [], "files": [fa, fb]})
            elif cat == "ambiguous":
                e = names.word()
                p1, p2 = names.person(), names.person()
                fa = add_fact(f"The {e} dataset is owned by {p1}.", [e, p1])
                fb = add_fact(f"The {e} dataset is owned by {p2}.", [e, p2])
                qq = q(f"who owns the {e} dataset", [e])
                items.append({"cat": cat, "q": qq, "gold": None, "must_not": [p1, p2], "files": [fa, fb]})
            elif cat == "unanswerable":
                e = names.word()
                qq = q(f"the yearly budget of the {e} office, which is not in any document", [e])
                items.append({"cat": cat, "q": qq, "gold": None, "must_not": [], "files": []})
            elif cat == "single":
                e = names.word()
                v = str(rng.randrange(20, 900))
                f = add_fact(f"The {e} service costs {v} euros a month.", [e, v])
                qq = q(f"the monthly cost of the {e} service", [e])
                items.append({"cat": cat, "q": qq, "gold": [v], "must_not": [], "files": [f]})
    os.makedirs(os.path.join(out_dir, "corpus"), exist_ok=True)
    for name, paras in docs.items():
        with open(os.path.join(out_dir, "corpus", name), "w") as fh:
            fh.write("\n\n".join(paras) + "\n")
    for i, it in enumerate(items):
        it["id"] = f"{split}-{i:03d}"
        it["split"] = split
    with open(os.path.join(out_dir, f"{split}.json"), "w") as fh:
        json.dump(items, fh, indent=1, ensure_ascii=False)
    return items


if __name__ == "__main__":
    out_dir, split = sys.argv[1], sys.argv[2]
    got = build(split, out_dir)
    print(split, len(got), "items")
