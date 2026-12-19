"""Synthetic query/evidence pairs with a declared split, for the span reader.

Every row is a small document with one planted answer and three kinds of
distractor, plus the question that asks for it. What is held out is a property
of the row, not a hope: a split declares which of templates, entities and
values may appear, and the groups are disjoint by construction, so a score on
`heldout_template` cannot have seen the phrasing it is measured on.

The three axes are separated because they fail differently:

* **template** - the question is phrased in a way the head never trained on,
  while the answer and the document shape are familiar. This is the reader's
  paraphrase test.
* **entity** - the subject is a name never seen, so nothing about *this* name
  can be memorised; only the surrounding structure is known.
* **value** - the answer itself is new. A reader that learned "answers are
  dollar amounts" still has to copy the exact bytes.

`train` and `id` share every group; `id` is the in-distribution control that
says whether a held-out drop is the split or just the sample.
"""

import random

# Entity names, split by group. Two tokens on purpose: the gold value and the
# subject are then both multi-token spans, which is where a byte-offset bug
# shows up instead of hiding.
ENTITIES_SEEN = [
    "Alice Moreno", "Ben Okafor", "Carla Ruiz", "Dmitri Sokolov",
    "Elena Petrova", "Farid Haddad", "Grace Lin", "Hugo Almeida",
    "Iris Nakamura", "Jonas Weber", "Keiko Tanaka", "Luis Ortega",
    "Maya Sharma", "Nikos Papas", "Olga Ivanova", "Pablo Neruda",
    "Quinn Doyle", "Rosa Delgado", "Samir Khan", "Tessa Brouwer",
    "Umar Farouk", "Vera Novotna", "Wes Carter", "Yara Haddad",
]
ENTITIES_UNSEEN = [
    "Amara Diallo", "Boris Petrov", "Celine Marchand", "Dario Fontana",
    "Esme Whitaker", "Felix Braun", "Gita Raman", "Henrik Olsen",
    "Ines Barbosa", "Jasper Cole", "Kira Volkova", "Leandro Silva",
    "Mira Haddad", "Nolan Reyes", "Orla Byrne", "Piet Vermeer",
    "Rania Aziz", "Sven Lindqvist", "Tara Mistry", "Ugo Ricci",
    "Valeria Cruz", "Wren Ashby", "Yusuf Demir", "Zara Osei",
]

# One value list per attribute. Indices 0-3 are seen in training, 4-7 are the
# held-out evaluation group and 8-11 are augmentation values: they appear as
# the gold only in augmented training rows, so the head meets a value it has
# never seen without the held-out group being contaminated by them.
VALUES = {
    "employer": ["Acme Corp", "Northwind Labs", "Contoso", "Fabrikam",
                 "Initech", "Globex", "Umbrella Health", "Cedar Works",
                 "Hooli", "Vandelay Industries", "Soylent", "Aperture Science"],
    "city": ["Springfield", "Riverdale", "Lisbon", "Monterrey",
             "Tbilisi", "Porto", "Cork", "New York",
             "Gotham", "Buenos Aires", "Reykjavik", "Kuala Lumpur"],
    "phone": ["555-0134", "555-0198", "555-0110", "555-0177",
              "555-0165", "555-0121", "555-0188", "555-0143",
              "555-0150", "555-0172", "555-0191", "555-0106"],
    "amount": ["40 dollars", "25 dollars", "1,200 dollars", "80 dollars",
               "315 dollars", "9 dollars", "640 dollars", "52 dollars",
               "72 dollars", "450 dollars", "18 dollars", "990 dollars"],
    "date": ["12/05/26", "March 3", "Friday", "21/12/26",
             "April 9", "Monday", "07/01/27", "October 2",
             "June 5", "15/03/27", "Wednesday", "November 11"],
    "item": ["oat milk", "sourdough bread", "sparkling water", "olive oil",
             "green tea", "peanut butter", "rice vinegar", "dark chocolate",
             "black beans", "maple syrup", "sea salt", "almond milk"],
}
N_VALUE_SEEN = 4
N_VALUE_UNSEEN = 8

# Question templates per attribute. The split is by template string, so a
# held-out phrasing is unseen for every attribute it could belong to.
QUESTIONS = {
    "employer": [
        "Where does {entity} work?",
        "Who employs {entity}?",
        "What is {entity}'s employer?",
        "Which company is {entity} with?",
        "Where is {entity} employed?",
    ],
    "city": [
        "Where does {entity} live?",
        "What city is {entity} in?",
        "Where is {entity} based?",
        "Which city does {entity} call home?",
    ],
    "phone": [
        "What is {entity}'s phone number?",
        "How can I reach {entity}?",
        "What number should I call for {entity}?",
        "What is the phone for {entity}?",
    ],
    "amount": [
        "How much did {entity} pay?",
        "What did {entity} owe?",
        "What was the invoice for {entity}?",
        "How much is {entity}'s bill?",
    ],
    "date": [
        "When is {entity}'s appointment?",
        "What date is {entity} scheduled for?",
        "When is the meeting with {entity}?",
        "What day works for {entity}?",
    ],
    "item": [
        "What did {entity} order?",
        "What does {entity} need from the store?",
        "What is on {entity}'s list?",
        "What should I get for {entity}?",
    ],
}

# Statement templates; the value is always written verbatim, so the gold span
# is a real slice of the document and not a paraphrase of one.
STATEMENTS = {
    "employer": [
        "{entity} works at {value}.",
        "{value} employs {entity}.",
        "{entity} has worked at {value} since 2019.",
        "At {value}, {entity} leads the design team.",
    ],
    "city": [
        "{entity} lives in {value}.",
        "{value} is where {entity} lives.",
        "{entity} moved to {value} last spring.",
        "{entity} keeps an office in {value}.",
    ],
    "phone": [
        "{entity}'s phone number is {value}.",
        "You can reach {entity} at {value}.",
        "{value} is the number for {entity}.",
        "{entity} asked to be called at {value}.",
    ],
    "amount": [
        "{entity} paid {value} for the repair.",
        "The invoice for {entity} came to {value}.",
        "{value} is what {entity} owes.",
        "{entity} was quoted {value} by the shop.",
    ],
    "date": [
        "{entity}'s appointment is on {value}.",
        "{entity} is scheduled for {value}.",
        "The meeting with {entity} is {value}.",
        "{entity} will be out until {value}.",
    ],
    "item": [
        "{entity} ordered {value}.",
        "{value} is what {entity} needs from the store.",
        "{entity} put {value} on the list.",
        "For {entity}, the shop delivered {value}.",
    ],
}

# Sentences with no answer in them. They mostly share no words with the
# questions, so they cost candidates without competing for the answer.
FILLER = [
    "The office opens at nine on weekdays.",
    "A delivery van was parked outside all morning.",
    "The printer on the second floor is out of paper.",
    "Nobody answered the phone at the front desk.",
    "The weather turned cold after lunch.",
    "Parking is available behind the building.",
    "The quarterly report is still being reviewed.",
    "A new batch of envelopes arrived on Tuesday.",
    "The corridor lights flicker when it rains.",
    "The team is planning a short break next month.",
]

ATTRIBUTES = tuple(QUESTIONS)

# Which group a template, entity or value belongs to is a pure function of its
# text, so a split cannot drift when a list is reordered. Templates are dealt
# out within an attribute so every attribute has held-out phrasings.
_TEMPLATE_SPLIT = {}


def _assign_template_splits(fraction_unseen=1 / 3):
    if _TEMPLATE_SPLIT:
        return
    for attr, qs in QUESTIONS.items():
        n_unseen = max(1, round(len(qs) * fraction_unseen))
        for i, q in enumerate(qs):
            _TEMPLATE_SPLIT[q] = "unseen" if i < n_unseen else "seen"


def template_group(template):
    """'seen' or 'unseen' for one question template."""
    _assign_template_splits()
    return _TEMPLATE_SPLIT[template]


def value_group(attr, value):
    """'seen', 'unseen' (evaluation) or 'aug' (training augmentation)."""
    i = VALUES[attr].index(value)
    if i < N_VALUE_SEEN:
        return "seen"
    return "unseen" if i < N_VALUE_UNSEEN else "aug"


SPLITS = ("train", "id", "heldout_template", "heldout_entity",
          "heldout_value")


def _allowed(split):
    """Which groups of template, entity and value a split may draw from."""
    if split in ("train", "id"):
        return "seen", "seen", "seen"
    if split == "heldout_template":
        return "unseen", "seen", "seen"
    if split == "heldout_entity":
        return "seen", "unseen", "seen"
    if split == "heldout_value":
        return "seen", "seen", "unseen"
    raise ValueError("unknown split %r; expected one of %r" % (split, SPLITS))


def example(split, rng):
    """One row: query, evidence, gold span and the groups it was drawn from."""
    tg, eg, vg = _allowed(split)
    attr = rng.choice(ATTRIBUTES)
    templates = [q for q in QUESTIONS[attr] if template_group(q) == tg]
    entities = ENTITIES_SEEN if eg == "seen" else ENTITIES_UNSEEN
    values = [v for v in VALUES[attr] if value_group(attr, v) == vg]
    template = rng.choice(templates)
    entity = rng.choice(entities)
    value = rng.choice(values)
    query = template.format(entity=entity)

    entity_pool = ENTITIES_SEEN if eg == "seen" else ENTITIES_UNSEEN
    other_entity = rng.choice([e for e in entity_pool if e != entity])
    other_attr = rng.choice([a for a in ATTRIBUTES if a != attr])
    other_value = rng.choice([v for v in VALUES[other_attr]
                              if v != value])
    same_attr_other = rng.choice([v for v in VALUES[attr] if v != value])

    gold_sentence = rng.choice(STATEMENTS[attr]).format(
        entity=entity, value=value)
    sentences = [
        gold_sentence,
        # same subject, different attribute: the subject is not the answer
        rng.choice(STATEMENTS[other_attr]).format(
            entity=entity, value=other_value),
        # same attribute, different subject: the relation is not the answer
        rng.choice(STATEMENTS[attr]).format(
            entity=other_entity, value=same_attr_other),
        # the value again, on another subject: matching bytes is not enough
        rng.choice(STATEMENTS[attr]).format(
            entity=other_entity, value=value),
        rng.choice(FILLER),
        rng.choice(FILLER),
    ]
    rng.shuffle(sentences)
    evidence = " ".join(sentences)
    at = evidence.find(gold_sentence)
    gold_at = evidence.find(value, at) if at >= 0 else evidence.find(value)
    if gold_at < 0:                       # impossible: the gold sentence has it
        raise AssertionError("planted value missing from evidence")
    return {
        "split": split,
        "query": query,
        "evidence": evidence,
        "gold_start": gold_at,
        "gold_end": gold_at + len(value),
        "gold_text": value,
        "attribute": attr,
        "template": template,
        "template_group": template_group(template),
        "entity": entity,
        "entity_group": eg,
        "value_group": vg,
    }


def augment_value(row, rng):
    """Swap the gold value for an augmentation value, keeping the span valid.

    This is the training-time answer to a head that learned what a value looks
    like instead of where one sits: if the gold can be any of a family of
    strings, familiarity with the string cannot be the signal. The value is
    only swapped when it does not already occur elsewhere in the evidence, so
    the row keeps exactly one gold occurrence.
    """
    attr = row["attribute"]
    pool = [v for v in VALUES[attr]
            if value_group(attr, v) == "aug" and v not in row["evidence"]]
    if not pool:
        return row
    new = rng.choice(pool)
    out = dict(row)
    out["evidence"] = (row["evidence"][:row["gold_start"]] + new
                       + row["evidence"][row["gold_end"]:])
    out["gold_text"] = new
    out["gold_end"] = row["gold_start"] + len(new)
    out["value_group"] = "aug"
    return out


def corpus(split, n, seed=0):
    """`n` rows of one split, deterministic for (split, n, seed)."""
    rng = random.Random("%s:%s:%s" % (split, n, seed))
    return [example(split, rng) for _ in range(n)]
