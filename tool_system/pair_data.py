"""Training data for the knowledge-join pair scorer.

Byte-level SFT: a (document span, record) pair -> "related: yes|no".
The scorer's job in the model is to bridge same-subject pairs whose
vocabulary is disjoint (the lexical stage cannot see them) while refusing
shared-word traps. The frozen battery (pair_battery.json) is the gate and
is EXCLUDED from training - same classes, different seeds and values.

Stream format (packed, EOT-delimited, exactly like intent training):
    doc: <span>
    rec: <title> = <value>
    related: yes|no
"""
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BATTERY_FILE = os.path.join(HERE, "pair_battery.json")

OUT_DIR = os.environ.get("PAIR_DATA_OUT", "/data/ornith-byte/pairs")
SEED = 0

# topic classes: same subject, disjoint vocabulary between doc and record.
# dicts: docs (value-free sentences), title (record topic), values.
TOPICS = [
    {"title": "wifi", "values": ["net5", "acme-guest", "home-24g",
                                 "casa-roja-2g", "visitor-access"],
     "docs": ["The guest wireless network is called %s.",
              "Visitors should join the ssid named %s.",
              "The home router broadcasts the %s connection.",
              "Our broadband drops out; the %s network stays up.",
              "Connect the laptop to %s before the meeting."]},
    {"title": "dentist", "values": ["Dra. Lopez", "Dr. Muelas",
                                    "Dra. Rodriguez", "Dr. Smile"],
     "docs": ["Dra. %s sees patients at the dental clinic on Mondays.",
              "The tooth doctor %s recommends flossing twice a day.",
              "Teeth cleaning with %s is covered once a year.",
              "The dental hygienist books the next visit with %s."]},
    {"title": "car", "values": ["a blue 2014 golf", "a grey citroen",
                                "a red fiat", "a white peugeot"],
     "docs": ["The vehicle %s must be parked in the basement garage.",
              "My automobile insurance covers %s fully.",
              "The %s needs its oil changed this month.",
              "She drives %s to the office every morning."]},
    {"title": "gym", "values": ["Fitness One", "SportClub", "Gymnasio Del Sol",
                                "Iron House"],
     "docs": ["The fitness center %s is open until 10pm on weekdays.",
              "Cardio equipment at %s is on the second floor.",
              "The sports club %s offers yoga on Tuesdays.",
              "%s raised its monthly membership this year."]},
    {"title": "bank", "values": ["Santander", "Banco Nacion", "BBVA",
                                "Itau"],
     "docs": ["Financial services are handled by %s, not in branch offices.",
              "Salary payments arrive via %s transfers.",
              "%s charges a fee for international wires.",
              "The mortgage was refinanced at %s last spring."]},
    {"title": "vet", "values": ["Dr. Paws", "Dra. Huellas", "Clinica Animal",
                               "Dr. Whiskers"],
     "docs": ["The animal clinic %s treats dogs and cats on weekends.",
              "Bring the puppy to the pet physician %s for its shots.",
              "%s prescribed antibiotics for the cat's ear.",
              "Emergency visits to %s cost extra at night."]},
    {"title": "plumber", "values": ["Sr. Garcia", "Don Pipas",
                                    "Sanitarios Lopez", "Sr. Tubo"],
     "docs": ["The pipe fitting under the sink was repaired by %s.",
              "Water pressure issues need %s, not a handyman.",
              "%s replaced the kitchen faucet last winter.",
              "Call %s before the leak stains the ceiling."]},
    {"title": "bike", "values": ["a red trek", "a blue bianchi",
                                 "a green scott", "a black raleigh"],
     "docs": ["The two-wheeler %s lives in the shed during winter.",
              "She pedals %s to the market every Sunday.",
              "%s needs a new chain after the rainy season.",
              "The bicycle %s was serviced at the corner shop."]},
    {"title": "office", "values": ["acme tower", "the fifth floor",
                                  "the north wing", "suite 300"],
     "docs": ["The workplace occupies %s of the building.",
              "Headquarters moved; the workspace is now %s.",
              "Mail for the team goes to %s, not the street address.",
              "%s has the quiet rooms near the windows."]},
    {"title": "doctor", "values": ["Dr. House", "Dra. Curas",
                                  "Dr. Bernard", "Dra. Salas"],
     "docs": ["The medical appointment with %s is covered by the plan.",
              "The physician %s prescribed rest and plenty of water.",
              "%s ordered lab work before the next checkup.",
              "Prescription refills from %s arrive on Fridays."]},
    {"title": "pizza", "values": ["pepperoni", "margherita", "napolitana",
                                  "cuatro quesos"],
     "docs": ["The pizzeria's house specialty is the %s pie.",
              "Friday nights mean %s and a movie at home.",
              "The %s slice reheats better than the rest.",
              "Order the %s without olives for the kids."]},
    {"title": "florist", "values": ["Dona Petals", "Floreria Primavera",
                                    "La Flor", "Petals and Sons"],
     "docs": ["Wedding blooms were ordered from %s weeks in advance.",
              "The flower shop %s on the corner closes at noon.",
              "%s delivered the anniversary bouquet early.",
              "Roses from %s lasted nearly two weeks."]},
    {"title": "hotel", "values": ["18 a night", "ninety a night",
                                  "the Plaza", "the Meridian"],
     "docs": ["Overnight stays downtown average %s.",
              "The conference block is reserved at %s.",
              "%s includes breakfast for guests.",
              "Late checkout at %s costs half the daily rate."]},
    {"title": "sister", "values": ["Maria", "Lucia", "Ana", "Carmen"],
     "docs": ["My sibling from Cordoba, %s, visits every summer.",
              "%s borrowed the ladder again last weekend.",
              "The family reunion is at %s's place this year.",
              "%s calls every Sunday without fail."]},
    {"title": "coffee", "values": ["3 dollars", "the corner cafe",
                                   "cortado", "dark roast"],
     "docs": ["The espresso machine brews %s at noon.",
              "Morning standups run on %s from the cafe.",
              "%s keeps the whole floor awake through the afternoon.",
              "The kitchen stocks %s for the early shift."]},
    {"title": "parking", "values": ["25 dollars", "the basement level",
                                    "spot 41", "the garage on almafuerte"],
     "docs": ["The monthly pass costs %s at the office.",
              "Visitors leave cars in %s after hours.",
              "%s is the cheapest option downtown this year.",
              "The permit for %s renews in march."]},
    {"title": "medication", "values": ["metformin", "the blue inhaler",
                                       "lisinopril", "the evening dose"],
     "docs": ["The pharmacy refills %s every thirty days.",
              "Grapefruit juice interferes with %s, the doctor said.",
              "%s sits in the kitchen cabinet by the mug.",
              "The reminder for %s goes off at eight sharp."]},
    {"title": "laundry", "values": ["the ground floor", "tuesdays",
                                   "the card machine", "wool cycle"],
     "docs": ["The building machines live on %s.",
              "%s is when the washers free up earliest.",
              "The dryer needs %s for a full load.",
              "Someone left a red sock in %s again."]},
    {"title": "locksmith", "values": ["Sr. Llave", "the spare set",
                                      "the back door", "Don Cerrojo"],
     "docs": ["After the lockout %s rekeyed everything.",
              "%s lives under the plant pot, officially a secret.",
              "%s cut the copies on his bench in ten minutes.",
              "The deadbolt %s installed still turns smoothly."]},
    {"title": "piano", "values": ["the upright", "sonata quince",
                                 "the tuesday lesson", "Miss Ines"],
     "docs": ["Practice happens on %s before breakfast.",
              "%s is the one with the sticky middle pedal.",
              "Scales from %s drift up through the floor.",
              "%s charges by the month, cash only."]},
]

# shared-word traps: a content word overlaps but the subjects differ.
# (doc template, title, value) - the record must NOT be attached.
TRAPS = [
    ("The office park has a fountain and benches.", "parking",
     "25 dollars"),
    ("The parking attendant validates tickets at the desk.", "parking",
     "25 dollars"),
    ("The kitchen has a coffee machine from Italy.", "coffee",
     "3 dollars"),
    ("Coffee breaks are at ten in the common room.", "coffee",
     "3 dollars"),
    ("The meeting room A has a whiteboard and projector.", "meeting",
     "with Nina on monday"),
    ("The wifi password policy forbids sharing credentials.", "wifi",
     "net5"),
    ("The gym in the school hosts basketball practice.", "gym",
     "Fitness One"),
    ("The doctor of philosophy defended her thesis.", "doctor",
     "Dr. House"),
    ("The pizza oven burns wood, not gas.", "pizza", "pepperoni"),
    ("The hotel for stray cats is run by volunteers.", "hotel",
     "18 a night"),
    ("The bike lane on the avenue was repainted.", "bike", "a red trek"),
    ("The florist of ideas blooms in every debate.", "florist",
     "Dona Petals"),
    ("The dentist chair in the museum exhibit is antique.", "dentist",
     "Dra. Lopez"),
    ("The vet of the newsletter answers reader mail.", "vet", "Dr. Paws"),
    ("The plumber of the data pipeline was refactored.", "plumber",
     "Sr. Garcia"),
    ("The sister projects share one repository.", "sister", "Maria"),
    ("The bank of the river eroded after the storm.", "bank",
     "Santander"),
    ("The elevator car needs servicing this week.", "car",
     "a blue 2014 golf"),
]

# systematic trap templates: the record's OWN topic word appears in a doc
# about a DIFFERENT subject. These scale the trap class to volume - the
# 07/12 morning run taught a yes-bias (17/20 trap joins) because traps
# were 95 of 1338; the scorer must see traps as a first-class class.
TRAP_HEADS = ["room", "machine", "lane", "club", "art", "hours",
              "break", "notice", "policy", "project", "exhibit",
              "oven", "chair", "desk", "schedule", "sign"]
TRAP_PLACES = ["river", "canyon", "valley", "harbor", "story", "choir",
               "pipeline", "calendar", "cloud", "archive"]
TRAP_PRED = ["is being repaired", "was discussed in the meeting",
             "appears in the manual", "was mentioned during the tour",
             "needs a fresh coat of paint", "is closed for renovations",
             "won an award last spring", "was featured in the newsletter"]

# figurative / near-word traps: no shared content word (the lexical stage
# already refuses them) but the MODEL might over-generalize - these teach
# it that a join needs a real subject bridge, not metaphor.
SOFT_TRAPS = [
    ("The band plays at the stadium on Fridays.", "bank", "Santander"),
    ("She parked her thoughts and relaxed.", "car", "a blue 2014 golf"),
    ("The idea factory produced three patents.", "plumber", "Sr. Garcia"),
    ("The memory bank stores every byte.", "bank", "Santander"),
    ("The sports team's spirit lifted the whole town.", "gym",
     "Fitness One"),
]

# fluent traps: the record's topic word inside a natural, prose-quality
# academic/artistic/media sentence. The template traps above are stilted
# ("the wifi room was repaired"); the hard trap class reads like real
# prose, so the scorer must learn refusal on fluent forms too - same
# class, none of the battery's sentences or words-by-combination.
FLUENT_HEADS = ["history", "standards", "theory", "culture", "protocol",
                "etiquette", "mythology", "economics", "logistics",
                "architecture", "curriculum", "festival", "documentary",
                "mural", "exhibit", "lecture", "anthem", "montage"]
FLUENT_TAILS = ["is covered in the intro course",
                "is discussed in the first chapter",
                "was reviewed in the sunday edition",
                "appears throughout the museum wing",
                "is taught at the community center",
                "was featured in the travel segment",
                "fills the second half of the syllabus",
                "opens the season program this year",
                "was reprised at the gala dinner",
                "anchors the collector's catalogue"]

# fluent metonymy: "the bank of screens" class - the topic word names a
# physical array or figure of speech, not the user's subject.
FLUENT_OF = ["screens", "cameras", "lights", "speakers", "dials",
             "monitors", "switches", "antennas", "sensors"]
FLUENT_OF_TAILS = ["in the control room glows all night",
                   "in the studio needs recalibration",
                   "at the venue hums during setup",
                   "on the tower blinks after midnight",
                   "in the booth runs the whole show"]

CONTENT_STOP = {"the", "a", "an", "of", "to", "is", "are", "was", "were",
                "on", "in", "at", "for", "and", "or", "with", "from",
                "by", "not", "it", "its", "their", "has", "have",
                "that", "this", "every", "near", "after", "before",
                "when", "while"}


def _words(s, minlen=4):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower())
            if len(w) >= minlen and w not in CONTENT_STOP}


def _overlaps(doc, title, value, minlen=4):
    dw = _words(doc, minlen)
    rw = _words(title, minlen) | _words(value, minlen)
    for a in dw:
        for b in rw:
            if a == b or a.startswith(b) or b.startswith(a):
                return True
    return False


def build_battery_exclusions():
    """The frozen battery pairs never enter training."""
    ex = set()
    for it in json.load(open(BATTERY_FILE))["items"]:
        ex.add((it["doc"].lower(),
                it["record"]["title"].lower(),
                it["record"]["value"].lower()))
    return ex


def main():
    rng = random.Random(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    excluded = build_battery_exclusions()

    def emit(doc, title, value, label, out):
        key = (doc.lower(), title.lower(), value.lower())
        if key in excluded or key in _seen:
            return
        _seen.add(key)
        out.append({"doc": doc, "title": title, "value": value,
                    "label": label})

    _seen = set()

    rows = []
    # positives: doc(topic, instance A) x record(topic, instance B), A != B
    # - the doc mentions one instance, the record stores another: same
    # subject, disjoint surface vocabulary (exactly the join's real case)
    for t in TOPICS:
        for doc_t in t["docs"]:
            for v in t["values"]:
                for inst in t["values"]:
                    if inst == v:
                        continue
                    doc = (doc_t % inst) if "%s" in doc_t else doc_t
                    # only keep disjoint-vocabulary positives (the class
                    # the lexical stage misses); overlapping ones teach
                    # nothing the join cannot already do
                    if not _overlaps(doc, t["title"], v):
                        emit(doc, t["title"], v, "yes", rows)
                    # value-free variant: the real join case - the doc
                    # names the subject by a synonym ("fitness center")
                    # but neither instance; only the topic bridge
                    # carries it. Without these the scorer learns the
                    # shortcut "a value name appears in the doc -> yes"
                    # and refuses every genuinely disjoint span.
                    if "%s" in doc_t:
                        free = re.sub(r"\s+", " ",
                                      doc_t.replace("%s", "")).strip()
                        if free:
                            free = free[0].upper() + free[1:]
                        if free and not _overlaps(free, t["title"], v):
                            emit(free, t["title"], v, "yes", rows)
    # wrapper positives: the same disjoint-vocabulary core in natural
    # prose frames - the join sees records in running text, not bare
    # sentences
    pos_core = list(rows)
    for r in pos_core:
        for wrap in ("Also note: %s", "Per the latest memo: %s"):
            emit(wrap % r["doc"], r["title"], r["value"], "yes", rows)
    # easy negatives: cross-topic pairs
    n_pos = len(rows)
    for _ in range(n_pos):
        a, b = rng.sample(TOPICS, 2)
        doc_t = rng.choice(a["docs"])
        doc = doc_t % rng.choice(a["values"]) if "%s" in doc_t else doc_t
        emit(doc, b["title"], rng.choice(b["values"]), "no", rows)
    # traps: shared word, different subject (label no)
    for doc, title, value in TRAPS:
        assert _overlaps(doc, title, value, minlen=3), doc  # must share
        emit(doc, title, value, "no", rows)
        # paraphrase jitter on traps: prefix/suffix wrappers
        for wrap in ("Also note: %s", "For the record, %s", "%s This is in "
                     "the handbook.", "Per the latest memo: %s"):
            emit(wrap % doc, title, value, "no", rows)
    # scaled traps: each topic's own word in a doc about another subject
    # (metonymy + "the X of the Y" figurative forms), values varying
    for t in TOPICS:
        for _ in range(10):
            head, pred = rng.choice(TRAP_HEADS), rng.choice(TRAP_PRED)
            v = rng.choice(t["values"])
            doc = "The %s %s %s." % (t["title"], head, pred)
            emit(doc, t["title"], v, "no", rows)
            place = rng.choice(TRAP_PLACES)
            doc2 = "The %s of the %s %s." % (t["title"], place, pred)
            emit(doc2, t["title"], v, "no", rows)
    # fluent traps: prose-quality topic-word mentions - the class the
    # stilted templates above cannot teach
    for t in TOPICS:
        for _ in range(28):
            head = rng.choice(FLUENT_HEADS)
            tail = rng.choice(FLUENT_TAILS)
            v = rng.choice(t["values"])
            emit("The %s %s %s." % (t["title"], head, tail),
                 t["title"], v, "no", rows)
        for _ in range(12):
            of = rng.choice(FLUENT_OF)
            tail = rng.choice(FLUENT_OF_TAILS)
            v = rng.choice(t["values"])
            emit("The %s of %s %s." % (t["title"], of, tail),
                 t["title"], v, "no", rows)
    for doc, title, value in SOFT_TRAPS:
        emit(doc, title, value, "no", rows)

    rng.shuffle(rows)
    n_val = max(100, len(rows) // 20)
    va, tr = rows[:n_val], rows[n_val:]
    with open(os.path.join(OUT_DIR, "train.jsonl"), "w") as f:
        for r in tr:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT_DIR, "val.jsonl"), "w") as f:
        for r in va:
            f.write(json.dumps(r) + "\n")
    pos = sum(1 for r in rows if r["label"] == "yes")
    print("pair data: %d train / %d val (pos %d, neg-all-kinds %d)"
          % (len(tr), len(va), pos, len(rows) - pos))


if __name__ == "__main__":
    main()
