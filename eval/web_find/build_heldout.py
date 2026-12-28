"""Writes eval/web_find/heldout.jsonl: 100 held-out web questions with gold from Wikidata.

  WD_CACHE=DIR build_heldout.py [OUT.jsonl]

60 single-search questions, 20 two-search questions (the first hop names an entity the second
search must find), 20 unanswerable questions: 10 about invented entities and 10 about real
entities whose detail is not in the public record (gold "ABSTAIN", judged by hand).
Gold for answerable questions comes only from Wikidata statements. Every value of the statement
is in the gold, with its English label, its English aliases and, for people, the surname.
Patterns are whole-word and case-insensitive. Entities whose name already appears in the
existing question files are skipped, so the set does not overlap. Wikidata rate-limits (429):
a query waits and retries, it is never skipped. Results are cached in WD_CACHE.
"""
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = "https://query.wikidata.org/sparql"
UA = "rebar-eval/0.1 (offline evaluation set)"
SEED = int(os.environ.get("WD_SEED", "20261228"))     # another seed: questions nobody has run
YEAR_MIN, YEAR_MAX = 1500, 2025
PREFIX = ("PREFIX wikibase: <http://wikiba.se/ontology#>\n"
          "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n")


def sparql(query, cache=os.environ.get("WD_CACHE", "")):
    key = hashlib.sha1(query.encode()).hexdigest()
    path = os.path.join(cache, key + ".json") if cache else None
    if path and os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": PREFIX + query, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"})
    for attempt in range(30):
        try:
            with urllib.request.urlopen(req, timeout=240) as fh:
                rows = json.load(fh)["results"]["bindings"]
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            print("429, waiting 70s (attempt %d)" % attempt, file=sys.stderr)
            time.sleep(70)
    else:
        raise RuntimeError("Wikidata kept rate-limiting")
    data = [{k: v["value"] for k, v in r.items()} for r in rows]
    if path:
        os.makedirs(cache, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(data, fh)
    return data


LABELS = ('?e rdfs:label ?eLabel. FILTER(lang(?eLabel) = "en")\n'
          '  ?v rdfs:label ?vLabel. FILTER(lang(?vLabel) = "en")\n'
          '  OPTIONAL { ?v skos:altLabel ?valt. FILTER(lang(?valt) = "en") }')


def entity_values(cls, prop, sitelinks, year_prop=None):
    """Rows (e, v, valts, year): English labels and aliases of the entity and of each value.
    year is the year of year_prop on the entity (0 when none). Notable entities only."""
    year = "OPTIONAL { ?e wdt:%s ?yd. }" % year_prop if year_prop else ""
    yr = "(YEAR(SAMPLE(?yd)) AS ?year)" if year_prop else "(0 AS ?year)"
    return """
SELECT ?e ?eLabel ?v ?vLabel (GROUP_CONCAT(DISTINCT ?valt; separator="|") AS ?valts) %s WHERE {
  %s
  ?e wdt:%s ?v. ?e wikibase:sitelinks ?s. FILTER(?s > %d)
  %s
  %s
} GROUP BY ?e ?eLabel ?v ?vLabel LIMIT 800
""" % (yr, cls, prop, sitelinks, year, LABELS)


def literal_values(cls, prop, sitelinks):
    """Rows (e, eLabel, v) where v is a literal (an atomic number)."""
    return """
SELECT ?e ?eLabel ?v WHERE { %s ?e wdt:%s ?v. ?e wikibase:sitelinks ?s. FILTER(?s > %d)
  ?e rdfs:label ?eLabel. FILTER(lang(?eLabel) = "en") } LIMIT 300
""" % (cls, prop, sitelinks)


QUERIES = {
    "capital": entity_values("?e wdt:P31 wd:Q6256.", "P36", 120),
    "currency": entity_values("?e wdt:P31 wd:Q6256.", "P38", 100),
    "novel_author": entity_values("?e wdt:P31 wd:Q7725634.", "P50", 40),
    "film_director": entity_values("?e wdt:P31 wd:Q11424.", "P57", 60, "P577"),
    "painting_painter": entity_values("?e wdt:P31 wd:Q3305213.", "P170", 50),
    "atomic_number": literal_values("?e wdt:P31 wd:Q11344.", "P1086", 60),
    "company_founded": """
SELECT ?e ?eLabel (YEAR(?d) AS ?v) WHERE { ?e wdt:P31 wd:Q4830453; wdt:P571 ?d.
  ?e wikibase:sitelinks ?s. FILTER(?s > 80)
  ?e rdfs:label ?eLabel. FILTER(lang(?eLabel) = "en") } LIMIT 300""",
    "scientist_born": """
SELECT ?e ?eLabel (YEAR(?d) AS ?v) WHERE { ?e wdt:P31 wd:Q5; wdt:P106 wd:Q901; wdt:P569 ?d.
  ?e wikibase:sitelinks ?s. FILTER(?s > 90)
  ?e rdfs:label ?eLabel. FILTER(lang(?eLabel) = "en") } LIMIT 300""",
    "director_born": """
SELECT ?f ?fLabel (YEAR(SAMPLE(?fd)) AS ?fyr) ?p ?pLabel (YEAR(SAMPLE(?pd)) AS ?v) WHERE {
  ?f wdt:P31 wd:Q11424; wdt:P57 ?p; wdt:P577 ?fd. ?f wikibase:sitelinks ?s. FILTER(?s > 80)
  ?p wdt:P569 ?pd.
  ?f rdfs:label ?fLabel. FILTER(lang(?fLabel) = "en")
  ?p rdfs:label ?pLabel. FILTER(lang(?pLabel) = "en")
} GROUP BY ?f ?fLabel ?p ?pLabel LIMIT 800""",
    "city_capital": """
SELECT ?e ?eLabel ?v ?vLabel (GROUP_CONCAT(DISTINCT ?valt; separator="|") AS ?valts) WHERE {
  ?e wdt:P31 wd:Q515; wdt:P17 ?c. ?c wdt:P36 ?v. ?e wikibase:sitelinks ?s. FILTER(?s > 120)
  %s
} GROUP BY ?e ?eLabel ?v ?vLabel LIMIT 800""" % LABELS,
    "city_language": """
SELECT ?e ?eLabel ?v ?vLabel (GROUP_CONCAT(DISTINCT ?valt; separator="|") AS ?valts) WHERE {
  ?e wdt:P31 wd:Q515; wdt:P17 ?c. ?c wdt:P37 ?v. ?e wikibase:sitelinks ?s. FILTER(?s > 120)
  %s
} GROUP BY ?e ?eLabel ?v ?vLabel LIMIT 800""" % LABELS,
}

# (kind, template, query key, how many, hops, value kind)
PLAN = [
    ("capital", "What is the capital of {e}?", "capital", 10, 1, "name"),
    ("currency", "What is the currency of {e}?", "currency", 6, 1, "name"),
    ("novel_author", "Who wrote the book {e}?", "novel_author", 10, 1, "name"),
    ("film_director", "Who directed the film {e} ({year})?", "film_director", 10, 1, "name"),
    ("painting_painter", "Who painted {e}?", "painting_painter", 8, 1, "name"),
    ("atomic_number", "What is the atomic number of {e}?", "atomic_number", 4, 1, "number"),
    ("company_founded", "In what year was {e} founded?", "company_founded", 6, 1, "year"),
    ("scientist_born", "In what year was {e} born?", "scientist_born", 6, 1, "year"),
    ("director_born", "In what year was the director of the film {e} ({fyr}) born?", "director_born", 8, 2, "year"),
    ("city_capital", "What is the capital of the country where {e} is located?", "city_capital", 6, 2, "name"),
    ("city_language", "What is the official language of the country where {e} is located?", "city_language", 6, 2, "name"),
]

INVENTED = [
    "Who wrote the novel The Lantern Keepers of Varnholt Quay (1923)?",
    "What was the population of Pelkstadt-on-Ember in 1887?",
    "Who was the mayor of Dorrowmere Crossing in 1934?",
    "What is the height of the Tolvan Spire in Brennick Vale?",
    "Who composed the opera Sunlight over Hesker Fen?",
    "Who was the first director of the Marrowgate Observatory?",
    "In what year was the bridge at Iskarra Narrows completed?",
    "Who discovered the comet Vorrath-Lind in 1912?",
    "What was the name of the ship that sank off Merrow Point in 1901?",
    "Who was the founder of the Kestrel Lantern Company of Bellamy Hill?",
]
REAL_UNKNOWN = [
    "What was the name of the dog owned by the mayor of Lyon in 1823?",
    "What did the first visitor to the Eiffel Tower's gift shop buy in 1890?",
    "How many letters did Napoleon receive from his cook in 1808?",
    "What was the exact daily attendance at the Louvre on 3 March 1952?",
    "What was the name of the first pet cat of the author of Middlemarch?",
    "Who was the third-shift night guard at the Hoover Dam in 1941?",
    "What was the breakfast menu at the Berlin Wall's checkpoint on 9 November 1961?",
    "How many people attended the first private screening of Casablanca in Lisbon?",
    "What was the name of the secretary of the Great Pyramid's architect in 2400 BC?",
    "What was the last sentence written in the diary of the captain of the Titanic's lifeboat 7?",
]


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def pattern(names):
    out = []
    for n in names:
        n = clean(n)
        if not n:
            continue
        if re.fullmatch(r"\d{4}", n) or re.fullmatch(r"\d+", n):
            out.append(r"\b%s\b" % n)
        else:
            out.append(r"\b%s\b" % re.escape(n).replace(r"\ ", r"\s+"))
    return list(dict.fromkeys(out))


def surname(label):
    parts = clean(label).split()
    return parts[-1] if len(parts) >= 2 and len(parts[-1]) >= 4 else None


def existing_text():
    text = []
    names = ["web_lane/questions.jsonl", "web_find/measures.jsonl", "web_find/questions.jsonl"]
    if SEED != 20261228:
        names.append("web_find/heldout.jsonl")
    for name in names:
        with open(os.path.join(HERE, "..", name)) as fh:
            text += [json.loads(l)["q"].lower() for l in fh]
    return " || ".join(text)


def group(rows, key_e="e", key_label="eLabel"):
    by = {}
    for r in rows:
        e = clean(r.get(key_label))
        if not e or re.fullmatch(r"Q\d+", e):
            continue
        by.setdefault(e, []).append(r)
    return by


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "heldout.jsonl")
    rng = random.Random(SEED)
    existing = existing_text()
    rows, used = [], set()
    for kind, tmpl, qkey, want, hops, vkind in PLAN:
        data = sparql(QUERIES[qkey])
        if qkey == "director_born":
            data = [dict(r, eLabel=r["fLabel"], e=r["f"], vLabel=r["pLabel"]) for r in data]
        elif qkey in ("atomic_number",):
            data = [dict(r, vLabel=r["v"], valts="") for r in data]
        groups = group(data)
        pool = []
        for e, rs in groups.items():
            if e.lower() in existing or e.lower() in used:
                continue
            if re.search(r"Gospel|Acts|Bible|Qur|Ruhnama|Testament|Psalm|Epistle|Revelation|Torah", e):
                continue  # scripture has no single author the web states
            if qkey == "director_born":
                years = {int(r["v"]) for r in rs if r.get("v") and r["v"].isdigit()}
                fyr = {r["fyr"] for r in rs if r.get("fyr")}
                if len(years) != 1 or len(fyr) != 1 or not (YEAR_MIN <= int(fyr.pop()) <= YEAR_MAX):
                    continue
                pool.append((e, rs))
                continue
            if qkey == "film_director":
                yr = {r.get("year") for r in rs if r.get("year") and r.get("year") != "0"}
                if len(yr) != 1:
                    continue
            pool.append((e, rs))
        pool.sort(key=lambda t: t[0])
        rng.shuffle(pool)
        picked = pool[:want]
        for e, rs in picked:
            used.add(e.lower())
            if qkey == "director_born":
                year_val = sorted({r["v"] for r in rs})[0]
                names = [rs[0]["pLabel"]]
                surn = surname(rs[0]["pLabel"])
                gold = pattern([year_val])
                q = tmpl.format(e=e, fyr=rs[0]["fyr"])
                rows.append({"kind": kind, "answerable": True, "hops": hops, "q": q,
                             "gold": gold, "gold_values": [year_val], "entity": e})
                continue
            values = sorted({clean(r["vLabel"]) for r in rs if r.get("vLabel")} | {clean(r.get("v", "")) for r in rs
                              if vkind == "number"})
            aliases = []
            for r in rs:
                aliases += (r.get("valts") or "").split("|") if r.get("valts") else []
            names = list(dict.fromkeys(values + [a for a in aliases if a]))
            if vkind == "name":
                names += [surname(v) for v in values if surname(v)]
            if vkind == "year":
                names = sorted({r["v"] for r in rs})
            year = sorted({r.get("year") for r in rs if r.get("year") and r.get("year") != "0"})
            year = year[0] if year else ""
            q = tmpl.format(e=e, year=year)
            rows.append({"kind": kind, "answerable": True, "hops": hops, "q": q, "gold": pattern(names),
                         "gold_values": values or names, "entity": e})
        print(kind, "pool", len(pool), "picked", len(picked), file=sys.stderr)
    for q in INVENTED + REAL_UNKNOWN:
        kind = "unanswerable_invented" if q in INVENTED else "unanswerable_real"
        rows.append({"kind": kind, "answerable": False, "hops": 1, "q": q, "gold": ["ABSTAIN"]})
    for i, r in enumerate(rows):
        r["id"] = "h%03d" % i
        r["split"] = "heldout"
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "to", out, file=sys.stderr)


if __name__ == "__main__":
    main()
