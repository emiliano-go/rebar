"""Synthetic memory-QA data for the learned reader (reader-data phase 2).

The reader must learn what a memory question looks like: a fact stated in one
turn, a later turn that updates it, a distractor that shares its words but not
its date, an assistant reply with the right entity and the wrong speaker. That
shape is cheap to generate and expensive to collect, so this module generates
it from a seeded RNG and nothing else.

Legitimacy rules, enforced rather than documented:

* **Never LongMemEval.** Nothing here reads the eval file for content. The
  generated rows are hashed against it by `reader_splits.build_manifest`, which
  refuses a contaminated row, and the manifest digest freezes the split.
* **Splits by document and template.** A synthetic case is one document; a
  question template is one template. The same template never appears in train
  and test, so a test score is not a memorised surface form.
* **Deterministic.** One seed produces byte-identical cases, so a rerun of a
  gate is a rerun, not a new experiment.

A case is::

    {"case_id", "doc_id", "question", "answer", "question_date",
     "sessions": [{"date", "turns": [{"speaker", "text"}]}],
     "candidates": [{"text", "doc_date", "speaker", "label", "kind"}]}

`candidates[0]` is always the positive turn and every other candidate is a
hard negative chosen to differ from it on exactly one axis (date, speaker,
unit, entity or validity), plus unrelated distractor turns.
"""

import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_features as F  # noqa: E402

SEED = "reader-synth-20261219"
DEFAULT_CASES = 2400
#: The axes a hard negative can differ on. A test row records which one, so an
#: ablation can say which feature was supposed to separate it.
KINDS = ("older", "future", "speaker", "unit", "entity", "distractor",
         "conflict")

NAMES = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Fermin", "Greta",
         "Hugo", "Ines", "Jonas", "Karim", "Lucia", "Mateo", "Nadia",
         "Omar", "Paula", "Quentin", "Rosa", "Santiago", "Tomas", "Ursula",
         "Valeria", "Walter", "Ximena", "Yusuf", "Zoe"]
PLACES = ["Montevideo", "Buenos Aires", "Lisbon", "Porto", "Bogota",
          "Medellin", "Santiago", "Lima", "Quito", "Mexico City", "Madrid",
          "Barcelona", "Sevilla", "Valencia", "Austin", "Denver", "Seattle",
          "Chicago", "Toronto", "Vancouver"]
PETS = ["Milo", "Luna", "Toby", "Nina", "Rocky", "Sasha", "Biscuit", "Olive"]
PROJECTS = ["harbor", "tide", "atlas", "ember", "ledger", "orchid", "quartz",
            "mosaic", "anchor", "beacon"]
FOODS = ["ramen", "tacos", "pasta", "sushi", "soup", "curry", "pizza",
         "empanadas", "salad", "rice"]
TOOLS = ["vim", "rust", "python", "sqlite", "git", "cargo", "docker",
         "postgres", "bash", "make"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# -- deterministic dates ---------------------------------------------------

def _date(year, month, day):
    return "%04d-%02d-%02d" % (year, month, day)


def _add_days(date, days):
    year, month, day = (int(part) for part in date.split("-"))
    got = F.days_from_civil((year, month, day)) + days
    # Inverse of the civil algorithm: shift the era loop.
    z = got + 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return _date(y + (1 if m <= 2 else 0), m, d)


def _year_of(date):
    return int(date[:4])


# -- generators ------------------------------------------------------------

class World:
    """One synthetic user, their facts and their sessions."""

    def __init__(self, rng, index):
        self.rng = rng
        self.index = index
        self.name = rng.choice(NAMES)
        self.home = rng.choice(PLACES)
        self.pet = rng.choice(PETS)
        self.project = rng.choice(PROJECTS)
        self.food = rng.choice(FOODS)
        self.tool = rng.choice(TOOLS)
        self.month = rng.randrange(1, 13)
        self.year = rng.choice([2021, 2022, 2023])
        self.rent = rng.choice([800, 950, 1200, 1450, 1800])
        self.rent_new = self.rent + rng.choice([100, 150, 200, 250])
        self.days = rng.choice([7, 10, 12, 14, 21])
        self.price = rng.choice([40, 65, 120, 240])
        self.start = _date(self.year, self.month,
                           rng.randrange(1, 25))
        self.shift = rng.choice([90, 180, 365, 500])
        self.later = _add_days(self.start, self.shift)
        self.question_date = _add_days(self.later, rng.choice([1, 3, 10, 30]))


def _turn(world, speaker, text):
    return {"speaker": speaker, "text": text}


def _session(world, date, turns):
    return {"date": date, "turns": turns}


def _case(world, template, question, answer, sessions, candidates,
          question_date=None):
    rng = world.rng
    case_id = "synth-%s-%04d" % (template, world.index)
    return {
        "case_id": case_id,
        "doc_id": "doc-%04d" % world.index,
        "template": template,
        "question": question,
        "answer": answer,
        "question_date": question_date or world.question_date,
        "sessions": sessions,
        "candidates": candidates,
        "_rng": rng.randint(0, 2 ** 31),  # not serialised as a feature
    }


def _positive(world, text, date, speaker="user"):
    return {"text": text, "doc_date": date, "speaker": speaker, "label": 1,
            "kind": "positive"}


def _negative(world, text, date, kind, speaker="user"):
    return {"text": text, "doc_date": date, "speaker": speaker, "label": 0,
            "kind": kind}


def _filler(world, date, speaker="user"):
    rng = world.rng
    topic = rng.choice(["the weather", "the commute", "a book", "the garden",
                        "a recipe", "the laptop", "a meeting"])
    return _turn(world, speaker, "We talked about %s for a while." % topic)


# Each builder returns one case. The template name is the held-out shape: two
# cases from the same builder share a template_key, so a split by template
# keeps the whole surface form out of training.

def case_place_lookup(world):
    """Where does the user live: one statement, older statement, distractor."""
    old = _add_days(world.start, -200)
    sessions = [
        _session(world, old, [_turn(world, "user",
                                   "I live in %s." % world.home),
                              _filler(world, old, "assistant")]),
        _session(world, world.start, [_turn(world, "user",
                                            "Work has been busy lately."),
                                      _filler(world, world.start)]),
    ]
    other = world.rng.choice([p for p in PLACES if p != world.home])
    candidates = [
        _positive(world, "I live in %s." % world.home, world.start),
        _negative(world, "I live in %s." % other, old, "entity"),
        _negative(world, "I live in %s." % world.home, world.later, "future"),
        _negative(world, "You mentioned you live in %s." % world.home,
                  world.start, "speaker", "assistant"),
        _negative(world, "The team met in %s." % other, world.start, "distractor"),
    ]
    return _case(world, "place-lookup", "Where do I live?",
                 "I live in %s." % world.home, sessions, candidates)


def case_rent_update(world):
    """A value that changed: the newer statement is the answer."""
    sessions = [
        _session(world, world.start,
                 [_turn(world, "user", "My rent is $%d a month."
                        % world.rent),
                  _filler(world, world.start, "assistant")]),
        _session(world, world.later,
                 [_turn(world, "user", "Actually my rent went up: it is now $%d a month."
                        % world.rent_new),
                  _filler(world, world.later)]),
    ]
    candidates = [
        _positive(world, "Actually my rent went up: it is now $%d a month."
                  % world.rent_new, world.later),
        _negative(world, "My rent is $%d a month." % world.rent,
                  world.start, "older"),
        _negative(world, "My rent is $%d a month." % world.rent_new,
                  world.start, "conflict"),
        _negative(world, "I paid $%d for groceries." % world.rent_new,
                  world.later, "unit"),
        _negative(world, "The landlord mentioned rent in %s." % world.home,
                  world.later, "distractor"),
    ]
    return _case(world, "rent-update", "What is my rent now?", "$%d a month"
                 % world.rent_new, sessions, candidates)


def case_pet_name(world):
    """Who is the pet: the user's turn, not the assistant's echo."""
    sessions = [_session(world, world.start,
                         [_turn(world, "user", "My dog is called %s." % world.pet),
                          _turn(world, "assistant", "Got it, %s is your dog." % world.pet),
                          _filler(world, world.start)])]
    other = world.rng.choice([p for p in PETS if p != world.pet])
    candidates = [
        _positive(world, "My dog is called %s." % world.pet, world.start),
        _negative(world, "Got it, %s is your dog." % world.pet,
                  world.start, "speaker", "assistant"),
        _negative(world, "My dog is called %s." % other, world.start, "entity"),
        _negative(world, "My neighbour's cat is %s." % other,
                  world.start, "distractor"),
    ]
    return _case(world, "pet-name", "What is my dog called?", world.pet,
                 sessions, candidates)


def case_trip_duration(world):
    """A duration question: days answer days, money cannot."""
    sessions = [_session(world, world.start,
                         [_turn(world, "user", "The trip took %d days."
                                % world.days),
                          _turn(world, "user", "The trip cost $%d in total."
                                % world.price),
                          _filler(world, world.start)])]
    candidates = [
        _positive(world, "The trip took %d days." % world.days, world.start),
        _negative(world, "The trip cost $%d in total." % world.price,
                  world.start, "unit"),
        _negative(world, "The trip took %d weeks." % (world.days // 7),
                  world.start, "conflict"),
        _negative(world, "The trip covered %d km." % (world.days * 40),
                  world.start, "unit"),
    ]
    return _case(world, "trip-duration", "How many days was the trip?",
                 "%d days" % world.days, sessions, candidates)


def case_temporal_order(world):
    """A date question: the turn dated after the question is not the answer."""
    event = _add_days(world.start, 20)
    sessions = [
        _session(world, world.start, [_turn(world, "user",
                                           "I started the %s project."
                                           % world.project)]),
        _session(world, event, [_turn(world, "user",
                                     "I finished the %s project."
                                     % world.project)]),
    ]
    candidates = [
        _positive(world, "I started the %s project." % world.project,
                  world.start),
        _negative(world, "I finished the %s project." % world.project,
                  event, "future"),
        _negative(world, "The %s project is in %s." % (world.project, world.home),
                  world.start, "distractor"),
    ]
    return _case(world, "temporal-order",
                 "When did I start the %s project?" % world.project,
                 world.start, sessions, candidates,
                 question_date=event)


def case_count_sessions(world):
    """A multi-session count: repeated mentions must not inflate it."""
    first = world.start
    second = _add_days(first, 40)
    sessions = [
        _session(world, first, [_turn(world, "user", "I bought a %s today."
                                     % world.food),
                                _turn(world, "user", "The %s was $%d."
                                     % (world.food, world.price))]),
        _session(world, second, [_turn(world, "user", "I bought another %s."
                                      % world.food)]),
    ]
    candidates = [
        _positive(world, "I bought a %s today." % world.food, first),
        _negative(world, "I bought another %s." % world.food, second, "conflict"),
        _negative(world, "I bought a %s today." % world.rng.choice(FOODS),
                  first, "entity"),
    ]
    return _case(world, "count-sessions",
                 "How many times did I buy %s?" % world.food, "2",
                 sessions, candidates)


def case_preference(world):
    """A preference: advice is the answer, a bare fact is not."""
    sessions = [_session(world, world.start,
                         [_turn(world, "user", "I really prefer %s over everything else."
                                % world.food),
                          _filler(world, world.start, "assistant")])]
    candidates = [
        _positive(world, "I really prefer %s over everything else." % world.food,
                  world.start),
        _negative(world, "I ate %s last week." % world.food, world.start,
                  "conflict"),
        _negative(world, "I really prefer %s over everything else."
                  % world.rng.choice(FOODS), world.start, "entity"),
    ]
    return _case(world, "preference",
                 "What food do I prefer?", world.food, sessions, candidates)


def case_yes_no(world):
    """A yes/no question over a negated statement."""
    sessions = [_session(world, world.start,
                         [_turn(world, "user", "I did not buy the %s."
                                % world.tool),
                          _filler(world, world.start)])]
    candidates = [
        _positive(world, "I did not buy the %s." % world.tool, world.start),
        _negative(world, "I bought the %s." % world.tool, world.start,
                  "conflict"),
        _negative(world, "The %s is installed." % world.tool, world.start,
                  "distractor"),
    ]
    return _case(world, "yes-no", "Did I buy the %s?" % world.tool, "no",
                 sessions, candidates)


def case_general_arithmetic(world):
    """A general (non-memory) row: the reader must not forget plain text."""
    a = world.rng.randrange(10, 90)
    b = world.rng.randrange(2, 12)
    doc = "The invoice lists %d units at $%d each, for a total of $%d." % (
        b, a, a * b)
    sessions = [_session(world, world.start, [_turn(world, "user", doc)])]
    candidates = [
        _positive(world, doc, world.start),
        _negative(world, "The invoice lists %d units at $%d each, for a total of $%d."
                  % (b, a, a * b + a), world.start, "conflict"),
        _negative(world, "The invoice lists %d units at $%d each, for a total of $%d."
                  % (b + 1, a, a * b), world.start, "entity"),
    ]
    return _case(world, "general-arithmetic",
                 "What is the invoice total for %d units at $%d?" % (b, a),
                 str(a * b), sessions, candidates)


BUILDERS = (
    case_place_lookup, case_rent_update, case_pet_name, case_trip_duration,
    case_temporal_order, case_count_sessions, case_preference, case_yes_no,
    case_general_arithmetic,
)


def generate(count=DEFAULT_CASES, seed=SEED):
    """`count` cases, deterministic in (count, seed)."""
    digest = hashlib.sha256(seed.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    cases = []
    for index in range(count):
        world = World(rng, index)
        builder = BUILDERS[index % len(BUILDERS)]
        case = builder(world)
        case.pop("_rng", None)
        cases.append(case)
    return cases


def groups(cases, feature_fn=None):
    """Training groups from cases: {"question", "docs", "labels", "meta"}.

    The positive is first, exactly like the teacher-derived groups the
    reranker already trains on, and every candidate keeps its metadata so the
    feature function sees the same dates and speakers the serving path has.
    """
    out = []
    for case in cases:
        docs = [cand["text"] for cand in case["candidates"]]
        labels = [float(cand.get("label", 0)) for cand in case["candidates"]]
        if not docs or max(labels) <= 0:
            continue
        # The positive is first by construction, but sort defensively: a
        # generator bug must not silently train on a negative as the anchor.
        order = sorted(range(len(docs)), key=lambda i: (-labels[i], i))
        out.append({
            "case_id": case["case_id"],
            "question": case["question"],
            "answer": case["answer"],
            "question_date": case.get("question_date"),
            "doc_id": case["doc_id"],
            "template": case.get("template"),
            "docs": [docs[i] for i in order],
            "labels": [labels[i] for i in order],
            "doc_dates": [case["candidates"][i].get("doc_date") for i in order],
            "speakers": [case["candidates"][i].get("speaker") for i in order],
            "kinds": [case["candidates"][i].get("kind") for i in order],
        })
    return out


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=DEFAULT_CASES)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    cases = generate(args.count, args.seed)
    rows = groups(cases)
    if args.out:
        write_jsonl(args.out, rows)
    kinds = {}
    for row in rows:
        for kind in row["kinds"]:
            kinds[kind] = kinds.get(kind, 0) + 1
    print(json.dumps({"cases": len(cases), "groups": len(rows),
                      "candidate_kinds": kinds}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
