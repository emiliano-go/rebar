"""User wording: template families per intent, entity nouns with synonyms, and chat noise.

Two template families exist. "train" is used by train and most held-out sets. "paraphrase"
is held out: heldout_paraphrase uses only these templates, so its wording never appears in
training. Noise (case, punctuation, typos, slang, id surface forms) is applied on top of any
family. Ids keep their digits; the canonical id is the gold argument, whatever the surface form.
"""
from __future__ import annotations

import random
from typing import Any

NOUNS: dict[str, tuple[str, ...]] = {
    "contact": ("contact", "customer", "client"),
    "order": ("order", "purchase"),
    "ticket": ("ticket", "case"),
    "invoice": ("invoice", "bill"),
    "inventory": ("inventory item", "stock item", "sku"),
    "event": ("event", "meeting", "calendar entry"),
    "file": ("file", "document"),
    "thread": ("thread", "conversation"),
}
PLURALS = {"contact": "contacts", "order": "orders", "ticket": "tickets", "invoice": "invoices",
           "inventory": "inventory items", "event": "events", "file": "files",
           "thread": "threads"}
LINK_WORD = {"customer_id": "customer", "assignee_id": "assignee", "owner_id": "owner",
             "attendee_id": "attendee"}

TRAIN = {
    "get": ["What is the status of {noun} {id}?", "Show me the details for {noun} {id}.",
            "Look up {noun} {id} please.", "pull up {noun} {id}", "can you get {id} for me? it's a {noun}",
            "{noun} {id} - what's in it?", "tell me about {noun} {id}", "I need info on {noun} {id}."],
    "get_missing": ["Show me the {noun}.", "pull up that {noun}", "open the {noun} please",
                    "what's the status of the {noun}?", "I need details on a {noun}."],
    "supply": ["{id}", "it's {id}", "the id is {id}", "{id} pls", "the one is {id} i think"],
    "list": ["List up to {limit} {plural} with {enum} {value}.",
             "show {limit} {plural} where {enum} is {value}",
             "give me {limit} {plural} that have {enum} {value}"],
    "count": ["How many {plural} have {enum} {value}?", "count the {plural} with {enum} {value}",
              "how many {plural} are {value}"],
    "search": ["Find {plural} named {q}.", "search {plural} for {q}", "look for {noun} {q}"],
    "search_ambig": ["Find {plural} named {q}.", "search {plural} for {q}"],
    "coref": ["and who's the {link} on that one?", "what about the {link} of it?",
              "and the {link}?", "who is the {link} for that {noun}"],
    "repeat": ["what was the status again?", "remind me what that said", "what did it say again?"],
    "compute": ["What is {a} plus {b}?", "Add {a} and {b}.", "{a} minus {b}?",
                "Multiply {a} by {b}.", "what's {pct} percent of {amt}"],
    "smalltalk": ["thanks, that's all", "ok cool, bye", "hi there", "great, thank you!"],
    "offtopic": ["book me a flight to Lisbon", "what's the weather in Oslo tomorrow",
                 "play some jazz", "translate good morning into french"],
    "clarify_nonid": ["the one from yesterday", "the big one", "that one"],
}

PARA = {
    "get": ["could you bring up record {id}? i think it's the {noun} one",
            "whats {id}", "fetch the details of {noun} with {id}",
            "I'm after {noun} {id}, what does it say", "open up {id}"],
    "get_missing": ["which {noun} is it? i need to see one", "I want to check a {noun}, no id yet"],
    "supply": ["oh it's {id}", "{id}", "use {id}", "try {id}"],
    "list": ["any {plural} w/ {enum} {value}? just {limit} pls",
             "pick {limit} of the {plural} whose {enum} reads {value}",
             "which {plural} are {enum} {value}? show me up to {limit}"],
    "count": ["count the {plural} whose {enum} is {value}", "how many {plural} sit at {enum} {value}"],
    "search": ["anyone called {q}?", "is there a {noun} matching {q}", "hunt for {q} in the {plural}"],
    "search_ambig": ["anyone called {q}?", "hunt for {q} in the {plural}"],
    "coref": ["and the {link} on it, who?", "who's its {link}", "and its {link} then?"],
    "repeat": ["hmm say that again?", "what was it you found"],
    "compute": ["{a} - {b}, what's that", "whats {a} times {b}", "{pct}% of {amt}, go",
                "sum {a} and {b} for me"],
    "smalltalk": ["ty!", "perfect, that helps", "bye for now"],
    "offtopic": ["can you email my landlord", "what's 2 weeks from next tuesday in days",
                 "order me a pizza"],
    "clarify_nonid": ["the older one", "the one we talked about"],
}

FAMILIES = {"train": TRAIN, "paraphrase": PARA}
FILLERS = ("", "", "", "hey, ", "hi! ", "ok so ", "quick q: ", "yo ", "hmm ")
SUFFIX = ("", "", "", " thx", " pls", " asap", " ty", " :)")
SLANG = (("please", "pls"), ("you", "u"), ("right now", "rn"), ("for me", "4 me"),
         ("thanks", "thx"), ("because", "bc"), ("tomorrow", "tmrw"))


def surface_id(canonical: str, rng: random.Random, noun: str) -> str:
    """A user's way of writing a record id: canonical, lowercase, or with the noun instead."""
    prefix, digits = canonical.rsplit("-", 1) if "-" in canonical else (canonical, "")
    roll = rng.random()
    if roll < 0.55 or not digits:
        return canonical
    if roll < 0.7:
        return canonical.lower()
    if roll < 0.82:
        return f"{prefix}{digits}"
    if roll < 0.92:
        return f"{noun} {digits}"
    return f"#{digits}"


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4 or any(c.isdigit() for c in word):
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.random()
    if op < 0.4:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]   # swap neighbours
    if op < 0.7:
        return word[:i] + word[i + 1:]                          # drop a letter
    return word[:i] + word[i] + word[i:]                        # double a letter


def noise(text: str, rng: random.Random, level: float) -> str:
    """Chat-style noise. `level` in [0, 1] scales how often each kind applies."""
    out = text
    if rng.random() < level:
        for src, dst in SLANG:
            if rng.random() < 0.5:
                out = out.replace(src, dst)
    if rng.random() < level * 0.6:
        out = " ".join(_typo(w, rng) if rng.random() < 0.5 else w for w in out.split(" "))
    if rng.random() < level:
        out = out.lower()
    if rng.random() < level * 0.6:
        out = out.rstrip("?.!")
    if rng.random() < level * 0.5:
        out = out + rng.choice(SUFFIX)
    if rng.random() < level * 0.5:
        out = rng.choice(FILLERS) + out
    return out.strip()


def render(kind: str, family: str, rng: random.Random, *, domain: str | None = None,
           noise_level: float = 0.5, **slots: Any) -> str:
    """One user utterance. `kind` selects a template, `family` the template family."""
    from training.graph.datagen.worlds import DOMAINS  # local import keeps the module light

    templates = FAMILIES[family].get(kind) or TRAIN[kind]
    template = rng.choice(templates)
    noun = rng.choice(NOUNS[domain]) if domain else ""
    fill = {"noun": noun, "plural": PLURALS.get(domain, "items") if domain else "items"}
    fill.update(slots)
    if domain and "id" in slots and isinstance(slots["id"], str) and "-" in slots["id"]:
        fill["id"] = surface_id(slots["id"], rng, noun or "record")
    if "link" in slots:
        fill["link"] = LINK_WORD.get(slots["link"], slots["link"])
    if "enum" in slots and domain:
        fill["enum"] = DOMAINS[domain].enum
    text = template.format(**fill)
    text = noise(text, rng, noise_level)
    # The noise pass may lowercase the surface id; keep its digits and letters unchanged.
    return text
