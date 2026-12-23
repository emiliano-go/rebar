#!/usr/bin/env python3
"""Gates for the multi-hop web reader (web_reasoning.py).

The web is faked: ``fake_search`` serves a tiny fixed corpus keyed by the
words a query contains, and ``fake_fetch`` returns page bodies.  What is
pinned here is the reader's contract, not any search engine:

* a nested question is decomposed innermost-first and the asked clause last;
* a later hop's query contains what an earlier hop resolved (the chain is
  actually followed, not re-searched from the question each time);
* every proposed value is literally present in the evidence that supports
  it, so an answer can always be traced to a URL;
* an empty web abstains instead of inventing an answer;
* snippets-only mode reads snippets, fetch mode reads page bodies;
* the number next to the asked unit outranks a year in the same text;
* the hop cap bounds how many searches one question may spend;
* the same question twice gives the same answer.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from organ import web_reasoning as WR  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    if cond:
        print("PASS %s" % name)
    else:
        fails += 1
        print("FAIL %s %s" % (name, detail))


# ---------------------------------------------------------------------------
# fake web
# ---------------------------------------------------------------------------
#: (required words, hit).  A hit is served when every required word is in the
#: query, so a query that follows the chain reaches the next document.
CORPUS = [
    ({"expensive", "tea"},
     {"title": "Most expensive teas", "url": "https://tea.example/expensive",
      "snippet": "Da Hong Pao is widely listed as the most expensive tea in "
                 "the world, and it is produced in China."}),
    ({"china", "country"},
     {"title": "China - Wikipedia", "url": "https://en.wikipedia.org/wiki/China",
      "snippet": "China, officially the People's Republic of China, is a "
                 "country in East Asia. Its capital is Beijing."}),
    ({"capital"},
     {"title": "Capital of China", "url": "https://geo.example/china-capital",
      "snippet": "The capital of China is Beijing, the country's political "
                 "center, and it was founded as a city in 1046 BC."}),
    ({"sun", "superbowl", "halftime", "performer"},
     {"title": "Super Bowl LVIII halftime show",
      "url": "https://en.wikipedia.org/wiki/Super_Bowl_LVIII_halftime_show",
      "snippet": "Usher headlined the Super Bowl LVIII halftime show in "
                 "Paradise, Nevada, on February 11, 2024."}),
    ({"usher", "birthplace"},
     {"title": "Usher (musician) - Wikipedia",
      "url": "https://en.wikipedia.org/wiki/Usher",
      "snippet": "Usher Raymond IV was born in Dallas, Texas, and moved to "
                 "Atlanta, Georgia as a child."}),
    ({"dallas", "nfl", "games", "win"},
     {"title": "Dallas Cowboys 2024 season",
      "url": "https://nfl.example/cowboys-2024",
      "snippet": "The Dallas Cowboys finished the 2024 season with a 7-10 "
                 "record; the team won 7 games and lost 10."}),
    ({"president", "university"},
     {"title": "Yonsei University leadership",
      "url": "https://yonsei.example/president",
      "snippet": "Dong-Sup Yoon became president of Yonsei University in "
                 "2024. Han Kang graduated from Yonsei University."}),
    ({"han", "kang", "university"},
     {"title": "Han Kang - Wikipedia",
      "url": "https://en.wikipedia.org/wiki/Han_Kang",
      "snippet": "Han Kang is a South Korean writer who graduated from "
                 "Yonsei University in Seoul."}),
]

DEFAULT_HIT = {
    "title": "Generic page", "url": "https://generic.example/page",
    "snippet": "This page is a general overview with no specific answer.",
}

#: Body text served by fake_fetch for a URL (fetch mode).
PAGES = {
    "https://tea.example/expensive":
        "<html><body><p>Da Hong Pao is the most expensive tea in the world, "
        "produced in China.</p></body></html>",
    "https://en.wikipedia.org/wiki/China":
        "<html><body><p>China is a country in East Asia. Its capital is "
        "Beijing.</p></body></html>",
    "https://geo.example/china-capital":
        "<html><body><p>The capital of China is Beijing. It was founded as a "
        "city in 1046 BC.</p></body></html>",
}

CALLS = []


def fake_search(query, timeout=8.0):
    CALLS.append(query.lower())
    qwords = set(WR._stem(w) for w in WR.words(query.lower()))
    hits = []
    for required, hit in CORPUS:
        if {WR._stem(w) for w in required} <= qwords:
            hits.append(dict(hit))
    return hits or [dict(DEFAULT_HIT)]


def fake_fetch(url, timeout=8.0):
    if url in PAGES:
        return PAGES[url]
    raise RuntimeError("no body for %s" % url)


def snippet_only_fetch(url, timeout=8.0):
    raise RuntimeError("snippet-only")


# ---------------------------------------------------------------------------
# 1. decomposition
# ---------------------------------------------------------------------------
plan = WR.plan_question(
    "Some countries produce luxury goods. In April 2025, who is the richest "
    "billionaire (according to Forbes) from the country that produces the "
    "most expensive tea?")
gate("plan: final kind is person", plan.final_kind == "person", plan.final_kind)
gate("plan: time anchor carried", plan.time_anchors == ["April 2025"],
     plan.time_anchors)
gate("plan: modifier carried", plan.modifiers == ["according to Forbes"],
     plan.modifiers)
order = WR.descriptor_order(plan)
gate("plan: innermost descriptor first", order and plan.parts[order[0]].relation == "rel",
     [plan.parts[i].text for i in order])
gate("plan: main clause last",
     WR.main_index(plan) == 0 and 0 not in order, WR.main_index(plan))

plan2 = WR.plan_question(
    "In 2024, how many games did the NFL team from the birthplace of the "
    "performer at the 2024 Super Bowl halftime show win? Format your answer "
    "as a number.")
gate("plan: number ask", plan2.final_kind == "number", plan2.final_kind)
gate("plan: unit is games", plan2.unit == "games", plan2.unit)
gate("plan: format hint kept out of ask", "Format" not in plan2.ask, plan2.ask)

gate("ask: who -> person", WR.classify_ask("Who wrote this?") == "person")
gate("ask: how many -> number",
     WR.classify_ask("How many people live there?") == "number")
gate("ask: which year -> date",
     WR.classify_ask("In which year was it founded?") == "date")
gate("ask: where -> place",
     WR.classify_ask("Where is the team based?") == "place")

# ---------------------------------------------------------------------------
# 2. queries are keyword-shaped and follow the chain
# ---------------------------------------------------------------------------
CALLS.clear()
res = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    fake_search, fetch_fn=None, max_pages=2, max_hops=2)
gate("run: answered from the chain", res["status"] == "done" and bool(res["answer"]),
     res.get("reason"))
gate("run: answer is the capital", res["answer"].lower().startswith("beijing"),
     res["answer"])
gate("run: no question mark in any query",
     all("?" not in q for q in CALLS), CALLS)
gate("run: a later query carries an earlier hop's entity",
     any("china" in q for q in CALLS[1:]), CALLS)
gate("run: hop count bounded",
     len([h for h in res["hops"] if h["index"] <= 2]) <= 2, res["hops"])

# ---------------------------------------------------------------------------
# 3. provenance: every value is in the evidence that supports it
# ---------------------------------------------------------------------------
gate("prov: every candidate has a source",
     all(c["source"] for c in res.get("candidates") or []))
best = res["candidates"][0]
cited = [e for e in res["evidence"] if e["url"] == best["source"]]
gate("prov: the answer is quoted in its own cited evidence",
     bool(cited) and best["value"].lower() in cited[0]["text"].lower(),
     (best["value"], cited[:1]))
gate("prov: the answer line is the selected candidate",
     res["answer"] == best["value"], (res["answer"], best["value"]))
gate("prov: citation is S-prefixed",
     "[S1]" in res["value"] and "Sources:" in res["value"], res["value"][:80])
gate("prov: answer source is listed",
     any(src["url"] == res["candidates"][0]["source"]
         for src in res["sources"]),
     res["candidates"][:1])

# ---------------------------------------------------------------------------
# 4. snippets only vs fetch
# ---------------------------------------------------------------------------
CALLS.clear()
res_snip = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    fake_search, fetch_fn=snippet_only_fetch, max_pages=2, max_hops=2)
gate("snippet: still answers", res_snip["status"] == "done",
     res_snip.get("reason"))
gate("snippet: answer from snippet text",
     res_snip["answer"].lower().startswith("beijing"), res_snip["answer"])

CALLS.clear()
res_fetch = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    fake_search, fetch_fn=fake_fetch, max_pages=2, max_hops=2)
gate("fetch: answers", res_fetch["status"] == "done", res_fetch.get("reason"))
gate("fetch: answer from page body",
     res_fetch["answer"].lower().startswith("beijing"), res_fetch["answer"])

# ---------------------------------------------------------------------------
# 5. no evidence -> abstain, never a guess
# ---------------------------------------------------------------------------
empty = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    lambda q, t: [], fetch_fn=None)
gate("empty web: abstains", empty["status"] == "abstain", empty)
gate("empty web: no answer", empty["answer"] == "" and empty["value"] == "",
     empty["answer"])

# ---------------------------------------------------------------------------
# 6. numbers: the asked unit outranks a year
# ---------------------------------------------------------------------------
spans = WR.extract_spans(
    "It was founded in 1046 BC and now has 70 floors in one tower.", "number",
    unit="floors")
scores = {v: s for v, s in spans}
gate("number: floors figure outranks the year",
     scores.get("70", 0) > scores.get("1046", 1), scores)

# ---------------------------------------------------------------------------
# 7. hop cap
# ---------------------------------------------------------------------------
calls_before = len(CALLS)
WR.run_web_reasoning(
    "In 2024, how many games did the NFL team from the birthplace of the "
    "performer at the 2024 Super Bowl halftime show win?",
    fake_search, fetch_fn=None, max_pages=2, max_hops=1)
# one descriptor + up to two final queries
gate("cap: max_hops=1 bounds searches", len(CALLS) - calls_before <= 3,
     CALLS[calls_before:])

# ---------------------------------------------------------------------------
# 8. determinism
# ---------------------------------------------------------------------------
first = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    fake_search, fetch_fn=None, max_pages=2, max_hops=2)
second = WR.run_web_reasoning(
    "What is the capital of the country that produces the most expensive tea?",
    fake_search, fetch_fn=None, max_pages=2, max_hops=2)
gate("determinism: same question, same answer",
     first["answer"] == second["answer"] and first["value"] == second["value"],
     (first["answer"], second["answer"]))

# ---------------------------------------------------------------------------
# 9. reading quality filter
# ---------------------------------------------------------------------------
gate("readable: prose kept",
     WR._readable_sentence("The Dallas Cowboys won seven games in the 2024 "
                            "season, finishing with a winning record."))
gate("readable: table debris dropped",
     not WR._readable_sentence(
         'Vanessa Hudgens [ 1 ] #</span>F9EFAA"}]]}\'>Highlights 3 hours, '
         '23 minutes [ 3 ] 9.9% ( Nielsen ratings ) [[File:x.png]]'))
gate("readable: markup dropped",
     not WR._readable_sentence(
         "The 96th Academy Awards took place on March 10, 2024 at the Dolby "
         "Theatre in Los Angeles [[1]] with 19.5 million viewers."))

# ---------------------------------------------------------------------------
# 10. question-copied values are not answers
# ---------------------------------------------------------------------------
recs = WR.candidates_for(
    [WR.Passage(text="Forbes is a magazine about billionaires in China.",
                url="https://forbes.example", title="Forbes", hop=1, rank=0)],
    "org", question="Who publishes Forbes?", attribute=["forbes"])
gate("copied value penalized",
     not recs or recs[0].value.lower() != "forbes",
     [c.value for c in recs])

print()
print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
