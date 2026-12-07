"""Tests for the recursive research loop, against a stub corpus."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import research_loop

TOPIC = "the Ardia border question"

PARTS = ["trade", "treaty", "port", "garrison", "shipping", "customs"]

LINES = [
    "Note {n}: the {p} file met the {q} file and the Ardia border question "
    "stayed open.",
    "Note {n}: delegates linked the {p} minutes to the {q} audit without "
    "deciding.",
    "Note {n}: the {p} record was reopened after the Ardia review of the {q} "
    "file.",
    "Note {n}: observers tied the {p} dispute to the {q} question and the "
    "border.",
    "Note {n}: the {p} arrangement stayed provisional while the {q} talks ran "
    "on.",
    "Note {n}: officials put the {p} question to the {q} delegation again.",
    "Note {n}: the Ardia delegation asked for the {p} minutes and the {q} "
    "record.",
    "Note {n}: a margin note in the {p} file cites the {q} file and the "
    "border question.",
]


def make_corpus():
    corpus = {}
    overview = []
    for i, part in enumerate(PARTS):
        overview.append("The Ardia border question divides into the %s file, "
                        "the %s record and the %s dispute." % (part, part, part))
    corpus["https://example.org/overview"] = {
        "title": "ardia border overview",
        "text": " ".join(overview),
    }
    for i, part in enumerate(PARTS):
        neighbour = PARTS[(i + 1) % len(PARTS)]
        text = " ".join(line.replace("{p}", part).replace("{q}", neighbour)
                        .replace("{n}", str(i + 1))
                        for line in LINES)
        corpus["https://example.org/%s" % part] = {
            "title": "ardia border %s" % part,
            "text": text,
        }
    corpus["https://example.org/bad"] = {"title": "ardia border bad",
                                          "text": ""}
    return corpus


CORPUS = make_corpus()


def search(query, limit=4):
    words = {w.lower() for w in query.split()}
    ranked = []
    for order, (url, row) in enumerate(CORPUS.items()):
        title = set(row["title"].lower().split())
        score = len(words & title)
        if score:
            ranked.append((score, order, url, row["title"]))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [{"url": url, "title": title}
            for _score, _order, url, title in ranked[:limit]]


def fetch(url, limit=200000):
    row = CORPUS.get(url)
    if row is None:
        raise IOError("no such source")
    if not row["text"]:
        raise IOError("source is empty")
    return row["text"][:limit]


fails = []
checks = [0]


def chk(name, cond, extra=""):
    checks[0] += 1
    if cond:
        print("PASS " + name)
    else:
        print("FAIL " + name + ("  " + str(extra) if extra else ""))
        fails.append(name)


result = research_loop.run(TOPIC, search, fetch, target_words=400,
                           max_rounds=6)

chk("reaches the requested size", result["met"], result["words"])
chk("grew over more than one round", len(result["rounds"]) >= 2,
    len(result["rounds"]))
chk("kept at least eight claims", len(result["claims"]) >= 8,
    len(result["claims"]))

urls = {src["url"] for src in result["sources"]}
chk("every claim has a real source",
    all(claim["url"] in urls for claim in result["claims"]))
chk("unreadable source was dropped", "https://example.org/bad" not in urls)
chk("no claim was kept twice",
    len({claim["text"] for claim in result["claims"]})
    == len(result["claims"]))
chk("later rounds search new parts",
    result["rounds"][1]["queries"] != result["rounds"][0]["queries"],
    result["rounds"][1]["queries"])
chk("narrower focus finds more in the same sources",
    len(result["rounds"]) >= 2 and result["rounds"][1]["claims"] > 0,
    [r["claims"] for r in result["rounds"]])
chk("citations resolve to numbered sources",
    "[1]" in result["markdown"] and "## Sources" in result["markdown"])
chk("every source is listed once",
    result["markdown"].count("## Sources") == 1
    and all(result["markdown"].count(url) == 1 for url in urls))

again = research_loop.run(TOPIC, search, fetch, target_words=400,
                          max_rounds=6)
chk("same input gives the same report", again["markdown"] == result["markdown"])

short = research_loop.run(TOPIC, search, fetch, target_words=100000,
                          max_rounds=1)
chk("shortfall is reported, not hidden",
    short["met"] is False and short["words"] < 100000, short["words"])

try:
    research_loop.run("   ", search, fetch)
    chk("empty topic raises", False)
except ValueError:
    chk("empty topic raises", True)

messy = ("[ 19 ] La extensión del framework de cálculo de reservoir hacia el "
         "Aprendizaje Profundo .")
chk("a foreign-language fragment is not a claim",
    research_loop.usable(research_loop.clean_line(messy)) is False)

cited = ('The method was introduced in 2001 by [ 19 ] Jaeger and Maass.')
cleaned = research_loop.clean_line(cited)
chk("citation markers go, the words stay",
    "[ 19 ]" not in cleaned and "introduced in 2001 by" in cleaned
    and cleaned.endswith("Jaeger and Maass."), cleaned)

fragment = ') The name "reservoir computing" was coined in Refs.'
chk("a leading bracket does not survive",
    research_loop.clean_line(fragment).startswith("The name"))

good = ("Reservoir computing uses a fixed dynamical system and trains only "
        "the readout layer on the recorded states.")
chk("a real sentence is a claim", research_loop.usable(good) is True)

def blocked_search(query, limit=4):
    research_loop.note("engines suspended: brave")
    return []


stuck = research_loop.run(TOPIC, blocked_search, fetch, target_words=100,
                          max_rounds=2)
chk("a suspended engine is reported, not hidden",
    isinstance(stuck["blocked"], str) and "suspended" in stuck["blocked"],
    stuck["blocked"])

research_loop.note("stale message from a previous run")
clean = research_loop.run(TOPIC, search, fetch, target_words=100000,
                          max_rounds=1)
chk("a run clears the previous run's problem", clean["blocked"] is None,
    clean["blocked"])

print("RESEARCH-LOOP-TEST-DONE %d/%d" % (checks[0] - len(fails), checks[0]))
sys.exit(1 if fails else 0)
