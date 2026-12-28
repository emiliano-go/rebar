"""Synthetic data generator for the reasoner's two heads (extractor and planner).

Every sentence is rendered from a phrasing family and slot values drawn from value lists.
Labels are exact by construction: each slot's tokens carry the slot's tag, so no span is
located after the fact. Chat noise (lowercase, dropped punctuation, chat spellings, one-letter
typos) is applied to template words and, rarely, to entity words; values are not typo'd so the
gold canonical value stays exact.

Held-out design (never seen in training):
  * phrasing families: each head has train families and disjoint test families;
  * entity words (first and last names) and attribute words: disjoint train and test lists.
Test subsets: `fam` (unseen families, seen words), `word` (seen families, unseen words),
`both` (unseen families and unseen words).

Usage: python gen_data.py --out /data/agent-work/wt-graph-arch/models/reasoner_heads/data
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import re
from pathlib import Path

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
SLOT_RE = re.compile(r"(\{\w+\})")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

# ---- value and word lists (train / test split where words are held out) ---------------

FIRST_TRAIN = """Ana Ben Carla Dev Eli Farah Gus Hana Ivan Jade Kofi Lena Milo Nadia Omar Priya Quinn
Rosa Sami Tara Uma Vik Wren Xavi Yara Zed Aditi Bruno Chloe Dario Elif Felix Greta Hugo Ines Jonah
Kai Lila Mateo Nora Oscar Pia Rafael Sofia Teo Ugo Vera Walt Amara Bashir Cosmo Dalia Emeka Fiona
Gideon Hollis Isla Jasper Kenji Liora Mika Noor Otto Pablo Rhea Soren Talia Umar Vesna Wes Yusuf
Zara Anika Bodhi Celine Dimitri Esme Fabio Galina Hamid Imani Jules Kaveh Leona Malik Nkechi Orla
Pietro Ravi Sunny Tomas Ursula Varun Willa Xenia Yosef Zoltan Ada Boris Cleo Dane Elsa Finn Gia
Hiro Ida Joss Kira Lars Mara Nico Opal Remy Sana Tove Ximena Yuki Zeynep""".split()
FIRST_TEST = """Mateus Odile Ravel Sigrid Tobiah Ilse Caspar Ondine Pavel Lucan Yvette Rocco Esra Wilhem
Nuala Korin Bettina Anselm Delphine Ezra Faye Gunnar Hevin Juno Kalani Lorcan Maelis Niamh Orin
Perpetua Quill Renata Solene Thiago Ulla Verner Zuri""".split()
LAST_TRAIN = """Okafor Lindqvist Moreno Patel Nakamura Haddad Kowalski Brennan Castillo Dubois Ferreira
Ivanova Jensen Khoury Larsen Mensah Novak Ortega Park Quintero Rossi Sato Tanaka Varga Weiss Yilmaz
Zhou Adeyemi Bergman Cruz Dimitrov Eriksen Fontaine Gallo Hoffman Iqbal Jovanovic Kaur Lopez Mori
Nilsson Oduya Petrov Reyes Silva Thorne Usman Vance Walsh Xu Yamamoto Zamora Ahmed Bell Chen Dahl""".split()
LAST_TEST = """Abara Brandt Csonka Delgado Esposito Foss Garrido Hallam Ilunga Juarez Kroll Lemaire Mbeki
Oyelaran Pascal Ruiz""".split()

CITY_TRAIN = """Oslo Lisbon Kyoto Denver Lagos Porto Leeds Bergen Quito Turin Austin Dublin Vienna Seoul
Recife Nagoya Tallinn Ghent Malmo Tucson Osaka Lyon Basel Cork Pune Accra Hobart Brno Split Sapporo
Ferrara Durban Kraków Geneva Boise Perth Toledo Mumbai Medellin Bologna Wellington Riga Utrecht
Zagreb Irvine Tampa Boston Madrid Hanoi Cairo Sofia Lima Dakar Helsinki Gdansk Valencia Rotterdam""".split()
CITY_TEST = """Lucerne Marseille Aarhus Cusco Tromso Hamburg Phoenix Kingston Nantes Gothenburg Adelaide
Bilbao Oaxaca Trieste Mombasa Quebec Tbilisi Fes Bratislava Christchurch""".split()

COLOR = "red blue green teal amber violet black white grey navy maroon olive cream".split()
FOOD = "ramen tacos paella curry pho falafel lasagna sushi dumplings bibimbap jollof pierogi".split()
EMPLOYER = "Northwind Halcyon Brightpath Quarry Tessera Orbital Lumen Cobalt Redwood Fenmark".split()
BREED = "beagle poodle whippet husky corgi collie labrador boxer terrier dachshund".split()
CAR = "Corolla Civic Golf Model3 Outback Focus Clio Fiesta Mazda3 Leaf".split()
BLOOD = ["A positive", "O negative", "B positive", "AB negative", "O positive", "A negative"]
HOMETOWN = "Ashford Brackley Carmody Dunmore Elgin Fairhope Galway Hexham".split()

ATTR_TRAIN = {
    "day": ["birthday", "date of birth", "start date", "move-in date", "contract end date",
            "wedding date", "last visit date", "lease start date", "last checkup date",
            "license renewal date", "policy start date", "trial end date", "first visit date",
            "date of hire", "visa expiry date"],
    "month": ["membership month", "renewal month", "billing month", "payment month",
              "fiscal month"],
    "year": ["graduation year", "year joined", "year founded", "year of purchase",
             "year started school", "year graduated"],
    "number": ["salary", "height", "weight", "number of kids", "distance to work",
               "monthly rent", "number of pets", "number of cars", "hours per week",
               "annual bonus", "number of siblings", "savings amount", "credit score",
               "number of rooms", "monthly budget"],
    "text": ["home city", "employer", "favorite color", "dog breed", "car model", "favorite food",
             "favorite band", "favorite movie", "job title", "spouse name", "school name",
             "preferred language", "pet name", "favorite sport", "coffee order", "nickname",
             "bank name"],
    "bool": ["vegetarian", "married", "smoker", "has a car", "owns a dog", "vegan", "retired",
             "employed", "subscribed"],
}
ATTR_TEST = {
    "day": ["passport expiry", "gym start date", "insurance renewal date"],
    "month": ["subscription month", "rent due month"],
    "year": ["first job year", "year of diagnosis"],
    "number": ["shoe size", "years at company", "hours of sleep"],
    "text": ["blood type", "hometown", "eye color"],
    "bool": ["left-handed", "pescatarian"],
}

UNITS = {"height": "cm", "weight": "kg", "distance to work": "km"}


def pick(rng, items):
    return items[rng.randrange(len(items))]


def gen_value(rng, cls: str, attr: str, words_test: bool):
    """Returns (surface_text, canonical_value, canonical_unit)."""
    if cls == "date_day":
        d = datetime.date(rng.randint(1948, 2025), rng.randint(1, 12), rng.randint(1, 28))
        m = MONTHS[d.month - 1]
        form = rng.randrange(5)
        if form == 0:
            text = d.isoformat()
        elif form == 1:
            text = f"{d.day} {m} {d.year}"
        elif form == 2:
            text = f"{m} {d.day}, {d.year}"
        elif form == 3:
            text = f"{d.day} {m[:3]} {d.year}"
        else:
            text = f"{d.day}th of {m} {d.year}" if d.day not in (1, 2, 3, 21, 22, 23) \
                else f"{d.day} {m} {d.year}"
        return text, d.isoformat(), ""
    if cls == "date_month":
        y, mo = rng.randint(1960, 2025), rng.randint(1, 12)
        form = rng.randrange(3)
        m = MONTHS[mo - 1]
        text = [f"{m} {y}", f"{m[:3]} {y}", f"{y}-{mo:02d}"][form]
        return text, f"{y}-{mo:02d}", ""
    if cls == "date_year":
        y = rng.randint(1950, 2026)
        return str(y), str(y), ""
    if cls == "number":
        if attr in UNITS:
            lo, hi = {"height": (140, 205), "weight": (45, 120), "distance to work": (1, 90)}[attr]
            n = rng.randint(lo, hi)
            return f"{n} {UNITS[attr]}", str(n), UNITS[attr]
        ranges = {"number of kids": (0, 5), "number of pets": (0, 4), "years at company": (1, 30),
                  "salary": (20000, 250000), "monthly rent": (300, 4000), "shoe size": (36, 47),
                  "number of cars": (0, 4), "hours per week": (5, 70), "annual bonus": (0, 40000),
                  "number of siblings": (0, 6), "savings amount": (100, 90000),
                  "credit score": (300, 850), "number of rooms": (1, 9), "monthly budget": (200, 5000),
                  "hours of sleep": (3, 10)}
        lo, hi = ranges.get(attr, (1, 500))
        n = rng.randint(lo, hi)
        return str(n), str(n), ""
    if cls == "text":
        pools = {"home city": CITY_TRAIN if not words_test else CITY_TEST,
                 "employer": EMPLOYER, "favorite color": COLOR, "dog breed": BREED,
                 "car model": CAR, "favorite food": FOOD, "blood type": BLOOD,
                 "hometown": HOMETOWN, "eye color": COLOR, "favorite band": EMPLOYER,
                 "favorite movie": CAR, "job title": EMPLOYER, "spouse name": FIRST_TRAIN,
                 "school name": CITY_TRAIN, "preferred language": FOOD,
                 "pet name": FIRST_TRAIN, "favorite sport": FOOD, "coffee order": FOOD,
                 "nickname": FIRST_TRAIN, "bank name": EMPLOYER}
        v = pick(rng, pools.get(attr, COLOR))
        return v, v.lower(), ""
    if cls == "bool":
        surface = pick(rng, ["yes", "no", "true", "false"])
        return surface, "true" if surface in ("yes", "true") else "false", ""
    raise ValueError(cls)


ATTR_CLASS = {}
for _cls, _names in ATTR_TRAIN.items():
    for _n in _names:
        ATTR_CLASS[_n] = {"day": "date_day", "month": "date_month", "year": "date_year",
                          "number": "number", "text": "text", "bool": "bool"}[_cls]
for _cls, _names in ATTR_TEST.items():
    for _n in _names:
        ATTR_CLASS[_n] = {"day": "date_day", "month": "date_month", "year": "date_year",
                          "number": "number", "text": "text", "bool": "bool"}[_cls]

# ---- extraction families: statement templates with entity/attribute/value slots ------------

EXTRACT_TRAIN = [
    "{E}'s {A} is {V}.",
    "{E} told me their {A} is {V}.",
    "{A} for {E}: {V}",
    "Note that {E} has {A} {V}.",
    "Update: the {A} of {E} changed to {V}.",
    "{E}'s {A}: {V} (confirmed by phone).",
    "Just so you know, {E} now has a {A} of {V}.",
    "{V} is {E}'s {A}.",
    "I think {E}'s {A} might be {V}.",
    "{E} recorded {A} as {V} on the form.",
    "Our records say {E}'s {A} is {V}, please keep that.",
    "{E}'s {A} is {V} and {E2}'s {A2} is {V2}.",
    "Set {A} to {V} for {E}.",
    "{P} {A} is {V}.",
    "I told you {P} {A} is {V}.",
    "Update: {P} {A} changed to {V}.",
    "Just so you know, {P} {A} is {V}.",
    "I think {P} {A} might be {V}.",
]
EXTRACT_TEST = [
    "For {E}, the {A} is {V}, as far as I recall.",
    "{E} -- {A}: {V}",
    "Heads up, {A} for {E} went to {V} last week.",
    "For me, {P} {A} is {V}, as far as I recall.",
    "Heads up, {P} {A} went to {V} last week.",
]
MULTI_FAMILIES = {"{E}'s {A} is {V} and {E2}'s {A2} is {V2}."}
# first person: the speaker is the entity "user"; the surface is the possessive "my", tagged ENT
FIRST_PERSON_SURFACE = "my"
FIRST_PERSON_ENTITY = "user"


def extract_render(template: str, slots: dict[str, tuple[str, str]], rng,
                   chat: bool) -> list[dict]:
    """slots: name -> (surface text, tag kind). Returns token dicts with tag and slot flags."""
    toks = []
    for part in SLOT_RE.split(template):
        if not part:
            continue
        if part.startswith("{") and part[1:-1] in slots:
            text, kind = slots[part[1:-1]]
            words = TOKEN_RE.findall(text)
            for i, w in enumerate(words):
                tag = ("B-" if i == 0 else "I-") + kind if kind else "O"
                toks.append({"tok": w, "tag": tag, "slot": kind})
        else:
            for w in TOKEN_RE.findall(part):
                toks.append({"tok": w, "tag": "O", "slot": None})
    return chat_noise(toks, rng, chat)


CHAT_SUBS = {"you": "u", "please": "pls", "because": "bc", "are": "r", "to": "2", "for": "4",
             "your": "ur", "okay": "ok", "thanks": "thx"}


def typo(word: str, rng) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(len(word) - 1)
    if rng.random() < 0.5:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i + 1:]


def chat_noise(toks: list[dict], rng, chat: bool) -> list[dict]:
    if not chat:
        return toks
    lower_all = rng.random() < 0.25
    for t in toks:
        if t["slot"] is None:
            if t["tok"].lower() in CHAT_SUBS and rng.random() < 0.6:
                t["tok"] = CHAT_SUBS[t["tok"].lower()]
            elif rng.random() < 0.05:
                t["tok"] = typo(t["tok"], rng)
        if lower_all:
            t["tok"] = t["tok"].lower()
    if toks and toks[-1]["slot"] is None and toks[-1]["tok"] in ".?" and rng.random() < 0.35:
        toks = toks[:-1]
    return toks


def surface(words: list[str]) -> str:
    return " ".join(words)


def gen_extract(n: int, families: list[str], rng, words_test: bool, family_tag_prefix: str,
                fam_id_base: int = 0):
    out = []
    for _ in range(n):
        fam_i = rng.randrange(len(families))
        template = families[fam_i]
        first, last = (pick(rng, FIRST_TEST if words_test else FIRST_TRAIN),
                       pick(rng, LAST_TEST if words_test else LAST_TRAIN))
        ent = pick(rng, [first, f"{first} {last}"])
        ent2 = pick(rng, FIRST_TEST if words_test else FIRST_TRAIN)
        attr_pool = ATTR_TEST if words_test else ATTR_TRAIN
        attrs_flat = [a for c in attr_pool.values() for a in c]
        a1 = pick(rng, attrs_flat)
        a2 = pick(rng, attrs_flat)
        c1, c2 = ATTR_CLASS[a1], ATTR_CLASS[a2]
        v1 = gen_value(rng, c1, a1, words_test)
        v2 = gen_value(rng, c2, a2, words_test)
        slots = {"E": (ent, "ENT"), "A": (a1, "ATTR"), "V": (v1[0], "VAL"),
                 "E2": (ent2, "ENT"), "A2": (a2, "ATTR"), "V2": (v2[0], "VAL")}
        first_person = "{P}" in template
        if first_person:
            slots["P"] = (FIRST_PERSON_SURFACE, "ENT")
        who = FIRST_PERSON_ENTITY if first_person else ent
        if template not in MULTI_FAMILIES:
            # single fact: drop the second-fact slots from the statement
            slots.pop("E2"), slots.pop("A2"), slots.pop("V2")
            facts = [(who, a1, v1)]
        else:
            facts = [(ent, a1, v1), (ent2, a2, v2)]
        toks = extract_render(template, slots, rng, chat=rng.random() < 0.4)
        words = [t["tok"] for t in toks]
        tags = [t["tag"] for t in toks]
        out.append({
            "words": words, "tags": tags, "family": f"{family_tag_prefix}{fam_i}",
            "facts": [{"entity": e, "attribute": a, "value": v[1], "unit": v[2],
                       "vtype": ATTR_CLASS[a], "surface": v[0]} for e, a, v in facts],
        })
    return out


# ---- planner families: a cue (tagged) followed by a tail with slots --------------------------
# Each piece: (family, cue text, tail template, goal kind, cue tag). Compound questions join
# pieces with "and". The cue words are tagged with the cue; ENT and ATTR slots are tagged too.
PIECES_TRAIN = [
    ("lookup_a", "what is", "{E}'s {A}", "lookup", "LOOKUP"),
    ("lookup_b", "whats", "{E}s {A}", "lookup", "LOOKUP"),
    ("lookup_c", "can you tell me", "{E}'s {A}", "lookup", "LOOKUP"),
    ("age_a", "how old is", "{E}", "age", "AGE"),
    ("age_b", "what's the age of", "{E}", "age", "AGE"),
    ("since_a", "how long since", "{E}'s {A}", "since", "SINCE"),
    ("until_a", "how many days until", "{E}'s {A}", "until", "UNTIL"),
    ("count_a", "how many", "{A} does {E} have", "count", "COUNT"),
    ("home_a", "where does", "{E} live", "home", "HOME"),
    ("lookup_d", "tell me", "{E}'s {A}", "lookup", "LOOKUP"),
    ("lookup_e", "i want to know", "{E}'s {A}", "lookup", "LOOKUP"),
    ("lookup_f", "what's", "{E}'s {A} again", "lookup", "LOOKUP"),
    ("age_c", "how many years old is", "{E}", "age", "AGE"),
    ("age_d", "how old would", "{E} be", "age", "AGE"),
    ("since_b", "how long ago did", "{E}'s {A} happen", "since", "SINCE"),
    ("home_b", "where does", "{E} stay", "home", "HOME"),
    ("home_c", "where is", "{E} based", "home", "HOME"),
    ("count_b", "how many", "{A} does {E} own", "count", "COUNT"),
    ("lookup_me_a", "what is", "{P} {A}", "lookup", "LOOKUP"),
    ("lookup_me_b", "tell me", "{P} {A}", "lookup", "LOOKUP"),
    ("since_me_a", "how long since", "{P} {A}", "since", "SINCE"),
    ("age_me_a", "how old am", "{I}", "age", "AGE"),
    ("count_me_a", "how many", "{A} do {I} have", "count", "COUNT"),
    ("home_me_a", "where do", "{I} live", "home", "HOME"),
]
PREFIXES = ["hey", "ok so", "btw", "hi", "question:", "ok", "um", "yo", "random q"]
PIECES_TEST = [
    ("lookup_t", "quick q: what's", "{E}'s {A}", "lookup", "LOOKUP"),
    ("age_t", "i need to know how old", "{E} is", "age", "AGE"),
    ("count_t", "how many", "{A} does {E} have, any idea", "count", "COUNT"),
    ("home_t", "where does", "{E} currently live", "home", "HOME"),
    ("since_t", "how long has it been since", "{E}'s {A}", "since", "SINCE"),
    ("lookup_me_t", "quick q: what's", "{P} {A}", "lookup", "LOOKUP"),
    ("age_me_t", "i need to know how old", "{I} am", "age", "AGE"),
    ("count_me_t", "how many", "{A} do {I} have, any idea", "count", "COUNT"),
    ("home_me_t", "where do", "{I} currently live", "home", "HOME"),
]
NONE_TRAIN = [
    "tell {E} hi from me",
    "remember that {E}'s {A} is {V}",
    "thanks, that helps a lot",
    "how are you today",
    "i am hungry, going to get lunch",
    "my phone died again",
    "say {V} to {E} for me",
    "what's the weather like in {V}",
    "do you know any good jokes",
    "can you send {E} a note",
    "can you call {E} tomorrow morning",
    "could you remind me to email {E}",
]
NONE_TEST = [
    "{E} and I went to {V} last year, it was fun",
    "can you draft a message to {E}",
    "is it going to rain in {V} tomorrow",
    "i am so tired today",
]


def render_slots(template: str, slots: dict, tag_kind_from_slot: bool = True) -> list[dict]:
    toks = []
    for part in SLOT_RE.split(template):
        if not part:
            continue
        if part.startswith("{") and part[1:-1] in slots:
            text, k = slots[part[1:-1]]
            ws = TOKEN_RE.findall(text)
            toks += [{"tok": w, "tag": ("B-" if i == 0 else "I-") + k, "slot": k}
                     for i, w in enumerate(ws)]
        else:
            toks += [{"tok": w, "tag": "O", "slot": None} for w in TOKEN_RE.findall(part)]
    return toks


def plan_piece(piece, rng, words_test: bool):
    family, cue_text, tail, kind, cue = piece
    pool_first = FIRST_TEST if words_test else FIRST_TRAIN
    pool_last = LAST_TEST if words_test else LAST_TRAIN
    first, last = pick(rng, pool_first), pick(rng, pool_last)
    ent = pick(rng, [first, f"{first} {last}"])
    attr_pool = ATTR_TEST if words_test else ATTR_TRAIN
    attr = pick(rng, [a for c in attr_pool.values() for a in c])
    slots = {"E": (ent, "ENT"), "A": (attr, "ATTR"), "V": (pick(rng, CITY_TRAIN), "VAL"),
             "P": (FIRST_PERSON_SURFACE, "ENT"), "I": ("I", "ENT")}
    cue_toks = [{"tok": w, "tag": ("B-" if i == 0 else "I-") + cue, "slot": None}
                for i, w in enumerate(TOKEN_RE.findall(cue_text))]
    toks = cue_toks + render_slots(tail, slots)
    first_person = "{P}" in tail or "{I}" in tail
    goal = {"kind": kind, "entity": FIRST_PERSON_ENTITY if first_person else ent,
            "attribute": attr if kind in ("lookup", "since", "until", "count") else None}
    return toks, goal


def gen_plan(n: int, pieces, none_templates, rng, words_test: bool, tag: str,
             prefixes=None):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.15:
            ent = pick(rng, FIRST_TEST if words_test else FIRST_TRAIN)
            attr_pool = ATTR_TEST if words_test else ATTR_TRAIN
            attr = pick(rng, [a for c in attr_pool.values() for a in c])
            slots = {"E": (ent, "ENT"), "A": (attr, "ATTR"), "V": (pick(rng, CITY_TRAIN), "VAL")}
            toks = render_slots(pick(rng, none_templates), slots)
            goals, family = [], "none"
        else:
            k = 2 if r < 0.4 else 1
            toks, goals, fams = [], [], []
            for j in range(k):
                piece = pick(rng, pieces)
                ptoks, goal = plan_piece(piece, rng, words_test)
                if j > 0:
                    toks.append({"tok": "and", "tag": "O", "slot": None})
                toks += ptoks
                goals.append(goal)
                fams.append(piece[0])
            family = "+".join(fams)
            toks = chat_noise(toks, rng, chat=rng.random() < 0.4)
            if prefixes and rng.random() < 0.3:
                lead = [{"tok": w, "tag": "O", "slot": None}
                        for w in TOKEN_RE.findall(pick(rng, prefixes))]
                toks = lead + toks
            if rng.random() < 0.8:
                toks.append({"tok": "?", "tag": "O", "slot": None})
        out.append({"words": [t["tok"] for t in toks], "tags": [t["tag"] for t in toks],
                    "goals": goals, "family": family})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-extract", type=int, default=14000)
    ap.add_argument("--n-plan", type=int, default=9000)
    ap.add_argument("--manifest",
                    default=str(Path(__file__).parent / "manifest.json"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    def write(name, rows):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))

    # extraction: train/dev from train families and words; tests by subset.
    # Calibration is a separate unseen-word split, never a slice of a test set.
    ex_train = gen_extract(args.n_extract, EXTRACT_TRAIN, rng, False, "tr")
    write("extract_train", ex_train[: int(0.9 * len(ex_train))])
    write("extract_dev", ex_train[int(0.9 * len(ex_train)):])
    ex_test_fam = gen_extract(800, EXTRACT_TEST, rng, False, "te")
    ex_test_word = gen_extract(800, EXTRACT_TRAIN, rng, True, "tr")
    ex_test_both = gen_extract(800, EXTRACT_TEST, rng, True, "te")
    write("extract_test_fam", ex_test_fam)
    write("extract_test_word", ex_test_word)
    write("extract_test_both", ex_test_both)

    pl = gen_plan(args.n_plan, PIECES_TRAIN, NONE_TRAIN, rng, False, "tr", PREFIXES)
    write("plan_train", pl[: int(0.9 * len(pl))])
    write("plan_dev", pl[int(0.9 * len(pl)):])
    pl_test_fam = gen_plan(600, PIECES_TEST, NONE_TEST, rng, False, "te")
    pl_test_word = gen_plan(600, PIECES_TRAIN, NONE_TRAIN, rng, True, "tr")
    pl_test_both = gen_plan(600, PIECES_TEST, NONE_TEST, rng, True, "te")
    write("plan_test_fam", pl_test_fam)
    write("plan_test_word", pl_test_word)
    write("plan_test_both", pl_test_both)

    # A separate RNG plus an explicit exclusion of test-row keys keeps
    # calibration disjoint from every test row while still using unseen
    # entity/attribute words.
    cal_rng = random.Random(args.seed + 7919)

    def _row_keys(rows):
        return {json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows}

    def gen_cal(make_row, count, test_groups):
        forbidden = set()
        for group in test_groups:
            forbidden |= _row_keys(group)
        rows, seen = [], set()
        while len(rows) < count:
            row = make_row(cal_rng)
            key = _row_keys([row]).pop()
            if key in forbidden or key in seen:
                continue
            seen.add(key)
            rows.append(row)
        return rows

    ex_cal = gen_cal(
        lambda rng: gen_extract(1, EXTRACT_TRAIN, rng, True, "cal")[0], 400,
        (ex_test_fam, ex_test_word, ex_test_both))
    pl_cal = gen_cal(
        lambda rng: gen_plan(1, PIECES_TRAIN, NONE_TRAIN, rng, True, "tr",
                             PREFIXES)[0], 300,
        (pl_test_fam, pl_test_word, pl_test_both))
    write("extract_cal_word", ex_cal)
    write("plan_cal_word", pl_cal)

    manifest = {
        "synthetic": True,
        "external_data": [],
        "generator": "training/reasoner/gen_data.py",
        "seed": args.seed,
        "encoder": "intfloat/e5-small-v2 (local HF cache, not redistributed)",
        "extract_families": {"train": EXTRACT_TRAIN, "test": EXTRACT_TEST},
        "plan_families": {"train": [p[0] for p in PIECES_TRAIN] + ["none"],
                          "test": [p[0] for p in PIECES_TEST] + ["none_test"]},
        "held_out": {
            "entity_first_names_test": FIRST_TEST, "entity_last_names_test": LAST_TEST,
            "attributes_test": ATTR_TEST, "cities_test": CITY_TEST,
        },
        "test_subsets": {
            "fam": "unseen phrasing families, seen words",
            "word": "seen phrasing families, unseen entity and attribute words",
            "both": "unseen families and unseen words",
        },
        "calibration": {
            "extract": "extract_cal_word.jsonl (separate unseen-word calibration split)",
            "plan": "plan_cal_word.jsonl (separate unseen-word calibration split)",
        },
        "outputs": {name: sum(1 for _ in (out / f"{name}.jsonl").open())
                    for name in ("extract_train", "extract_dev", "extract_test_fam",
                                 "extract_test_word", "extract_test_both", "plan_train",
                                 "plan_test_fam", "plan_test_word",
                                 "plan_test_both", "extract_cal_word",
                                 "plan_cal_word")},
        "data_dir": str(out),
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
