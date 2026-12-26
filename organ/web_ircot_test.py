#!/usr/bin/env python3
"""Healthy-path gates for the IRCoT web reader (web_ircot.py).

The web and the QA model are faked.  This pins the loop contract:
* one focused subquestion per hop, rewritten from the resolved entity;
* an embedded subject is resolved before the clause that mentions it;
* the final ask substitutes the resolved entity and keeps the time anchor;
* a final person phrase is resolved before the final question is asked;
* an empty web abstains.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from organ import web_ircot as WI  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    if cond:
        print("PASS %s" % name)
    else:
        fails += 1
        print("FAIL %s %s" % (name, detail))


def _words(text):
    return {w.lower().strip(".,;:?!'\"()") for w in text.split()}


CORPUS = [
    ({"super", "bowl", "halftime"},
     {"title": "Super Bowl LVIII halftime show",
      "url": "https://example.test/usher",
      "snippet": "Usher headlined the 2024 Super Bowl halftime show."}),
    ({"usher", "birthplace"},
     {"title": "Usher - Wikipedia", "url": "https://example.test/usher-bio",
      "snippet": "Usher was born in Dallas, Texas."}),
    ({"2024", "dallas", "games", "win"},
     {"title": "Dallas Cowboys 2024 season",
      "url": "https://example.test/cowboys-2024",
      "snippet": "The Dallas Cowboys won 7 games in 2024."}),
    ({"kickstarter", "marketing", "officer"},
     {"title": "Kickstarter CMO announcement",
      "url": "https://example.test/cmo",
      "snippet": "Courtney Brown Warren is Kickstarter's new CMO."}),
    ({"courtney", "business", "school", "attend"},
     {"title": "Courtney Brown Warren bio",
      "url": "https://example.test/cmo-bio",
      "snippet": "Courtney Brown Warren attended Harvard Business School."}),
    ({"eleventh", "dean", "harvard"},
     {"title": "Harvard Business School leadership",
      "url": "https://example.test/dean",
      "snippet": "Srikant Datar is the eleventh dean of Harvard Business School."}),
    ({"first", "wife", "donald", "trump"},
     {"title": "Donald Trump family", "url": "https://example.test/trump-family",
      "snippet": "Ivana Trump is the first wife of Donald Trump."}),
    ({"ivana", "born"},
     {"title": "Ivana Trump - Wikipedia", "url": "https://example.test/ivana",
      "snippet": "Ivana Trump was born in Czechoslovakia."}),
]

DEFAULT = {
    "title": "Generic page", "url": "https://example.test/generic",
    "snippet": "No relevant facts here.",
}

CALLS = []


def fake_search(query, timeout=8.0):
    CALLS.append(query.lower())
    qw = _words(query)
    hits = []
    for need, hit in CORPUS:
        if need <= qw:
            hits.append(dict(hit))
    return hits or [dict(DEFAULT)]


class FakeQA:
    def status(self):
        return {"model": "fake", "available": True}

    def answer(self, question, passages):
        q = question.lower()
        if "headlined" in q and "halftime" in q:
            return {"answer": "Usher", "score": 10.0, "passage": passages[0]}
        if "where was usher born" in q:
            return {"answer": "Dallas, Texas", "score": 10.0, "passage": passages[0]}
        if "how many games" in q and "dallas" in q:
            return {"answer": "7", "score": 10.0, "passage": passages[0]}
        if "kickstarter" in q and "chief marketing officer" in q:
            return {"answer": "Courtney Brown Warren", "score": 10.0,
                    "passage": passages[0]}
        if "business school did courtney brown warren attend" in q:
            return {"answer": "Harvard Business School", "score": 10.0,
                    "passage": passages[0]}
        if "eleventh dean" in q and "harvard business school" in q:
            return {"answer": "Srikant Datar", "score": 10.0,
                    "passage": passages[0]}
        if "first wife of donald trump" in q:
            return {"answer": "Ivana Trump", "score": 10.0,
                    "passage": passages[0]}
        if "where was ivana trump born" in q:
            return {"answer": "Czechoslovakia", "score": 10.0,
                    "passage": passages[0]}
        return None


qa = FakeQA()

# 1. Chain and final time anchor.
r = WI.run_web_reasoning_ircot(
    "In 2024, how many games did the NFL team from the birthplace of the "
    "performer at the 2024 Super Bowl halftime show win?",
    fake_search, qa=qa, max_hops=3)
gate("chain: final answer", r.get("answer") == "7", r.get("answer"))
gate("chain: performer resolved",
     any("usher" in str(x).lower() for x in r.get("resolved", [])),
     r.get("resolved"))
gate("chain: final question",
     "dallas" in (r.get("final_question") or "").lower()
     and "2024" in (r.get("final_question") or ""),
     r.get("final_question"))
gate("chain: first query is focused",
     "birthplace" not in CALLS[0] and "how many games" not in CALLS[0],
     CALLS[0])

# 2. Subject resolution inside a relative clause.
r = WI.run_web_reasoning_ircot(
    "Who is the eleventh dean of the business school that Kickstarter's new "
    "Chief Marketing Officer appointed in 2024 attended?",
    fake_search, qa=qa, max_hops=3)
gate("subject: CMO -> school -> dean",
     r.get("answer") == "srikant datar"
     and "Courtney Brown Warren" in r.get("resolved", [])
     and "Harvard Business School" in r.get("resolved", []),
     (r.get("answer"), r.get("resolved")))

# 3. Final person phrase resolution.
r = WI.run_web_reasoning_ircot(
    "In which country was the first wife of Donald Trump born?",
    fake_search, qa=qa, max_hops=3)
gate("final subject: wife -> birthplace",
     r.get("answer") == "czechoslovakia"
     and "Ivana Trump" in r.get("resolved", []),
     (r.get("answer"), r.get("resolved")))
gate("final subject: question rewritten",
     "ivana trump" in (r.get("final_question") or "").lower(),
     r.get("final_question"))

# 4. Empty web abstains.
class NoQA:
    def status(self):
        return {"model": "no-qa", "available": True}

    def answer(self, question, passages):
        return None


r = WI.run_web_reasoning_ircot(
    "Who is the eleventh dean of the business school that Kickstarter's new "
    "Chief Marketing Officer appointed in 2024 attended?",
    lambda q, t: [dict(DEFAULT)], qa=NoQA(), max_hops=3)
gate("empty: abstains", not r.get("answer") and r.get("status") == "abstain",
     r.get("status"))

print("WEB-IRCoT-TESTS %s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(1 if fails else 0)
