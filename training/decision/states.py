"""Graph states with the right decision, worked out by code: did we fulfil the request?

Two sources. Tool tasks from world.py, run call by call and checked against their goals. Question
tasks: invented facts, questions of one to three hops, and what documents, records and the web
would bring back, near misses included. No benchmark data. `held` uses relations, sentence forms
and tool domains that training never sees.
"""
from __future__ import annotations

import json
import random

from organ.graph.heads import GraphView
from training.decision.world import _UNSERVED, HELDOUT, TITLE, TRAIN, episode

ACTIONS = ("continue", "repair", "clarify", "abstain", "finish")

# relation: kind of its value, question forms, sentence forms
RELATIONS = {
    "director": ("person", ["who directed {x}", "the director of {x}"],
                 ["{x} was directed by {v}.", "{v} directed {x}.", "Director of {x}: {v}."]),
    "founder": ("person", ["who founded {x}", "the founder of {x}"],
                ["{x} was founded by {v}.", "{v} started {x}.", "{x} | founder | {v}"]),
    "author": ("person", ["who wrote {x}", "the author of {x}"],
               ["{v} wrote {x}.", "{x} is a book by {v}."]),
    "birthplace": ("city", ["where was {x} born", "the birthplace of {x}"],
                   ["{x} was born in {v}.", "Born in {v}, {x} moved away young.", "{x}, born: {v}."]),
    "headquarters": ("city", ["where is {x} based", "the city {x} has its head office in"],
                     ["{x} is headquartered in {v}.", "The head office of {x} is in {v}."]),
    "population": ("number", ["how many people live in {x}", "the population of {x}"],
                   ["{x} has a population of {v}.", "About {v} people live in {x}."]),
    "opened": ("year", ["when did {x} open", "the year {x} opened"],
               ["{x} opened in {v}.", "Since {v}, {x} has been open."]),
    "born_year": ("year", ["when was {x} born", "the birth year of {x}"],
                  ["{x} was born in the year {v}.", "{x} (born {v})."]),
}
HELD_RELATIONS = {
    "height": ("number", ["how tall is {x}", "the height of {x}"],
               ["{x} stands {v} metres tall.", "Height of {x}: {v} m."]),
    "river": ("city", ["which town does {x} flow into", "where {x} ends"],
              ["{x} flows into the sea at {v}.", "{x} reaches its mouth in {v}."]),
    "successor": ("person", ["who took over from {x}", "the successor of {x}"],
                  ["{x} was succeeded by {v}.", "{v} took over from {x}."]),
    "price": ("number", ["what does {x} cost", "the price of {x}"],
              ["{x} costs {v} euros.", "A {x} is priced at {v} euros."]),
}
# what a relation is asked about; anything not listed is asked about a named thing
SUBJECT = {"birthplace": "person", "born_year": "person", "successor": "person", "population": "city"}
_SYL = "ka lo mi ren tu vas del or an bri sol ne ta fen gu mar ix pol ve ran".split()
_MOVES = ("documents", "web", "records", "memory")
_NOTHING = ("Nothing found for that.", "I could not find that in the files.", "No matching record.",
            "The search returned no usable page.")


def _name(rng: random.Random, kind: str) -> str:
    word = lambda: "".join(rng.sample(_SYL, rng.choice((2, 2, 3)))).title()
    if kind == "person":
        return word() + " " + word()
    if kind == "city":
        return word() + rng.choice(("", " Bay", "ton", "ford", ""))
    if kind == "number":
        return format(rng.randint(12, 900000), ",")
    if kind == "year":
        return str(rng.randint(1840, 2026))
    return rng.choice(("The {}", "{}", "{} Works", "{} Museum", "Project {}")).format(word())


def _view(request: str, seen: list[dict], rng: random.Random) -> GraphView:
    return GraphView("t", request, len(seen), tuple(seen), max(0, rng.randint(9, 12) - len(seen)))


def question_states(rng: random.Random, held: bool) -> list[tuple[GraphView, str]]:
    """One question task, played out; a state after every observation."""
    table = {**HELD_RELATIONS, "founder": RELATIONS["founder"]} if held else RELATIONS
    hops = rng.choice((1, 2, 2, 3))
    chain = [rng.choice([r for r in table if r in SUBJECT] or list(table)) if hops > 1
             else rng.choice(list(table))]              # the last hop first
    while len(chain) < hops:
        # the hop before must yield what this one is asked about
        named = [r for r in table if table[r][0] == SUBJECT.get(chain[0])]
        if not named:
            break
        chain.insert(0, rng.choice(named))
    subject = _name(rng, SUBJECT.get(chain[0], "thing"))
    facts, x = [], subject
    for rel in chain:
        value = _name(rng, table[rel][0])
        facts.append((rel, x, value))
        x = value
    ask = subject
    for rel, _, _ in facts[:-1]:
        ask = rng.choice([q for q in table[rel][1] if q.startswith("the ")] or table[rel][1]).format(x=ask)
    last = facts[-1][0]
    request = rng.choice(["{}?", "{}?", "Can you find {}?", "I need to know {}.", "Tell me {}."]).format(
        rng.choice(table[last][1]).format(x=ask))
    seen, out = [], []

    def saw(status: str, text: str, action: str) -> None:
        seen.append({"move": rng.choice(_MOVES), "status": status, "text": text})
        out.append((_view(request, seen, rng), action))

    def said(rel: str, x: str, v: str) -> str:
        return rng.choice(table[rel][2]).format(x=x, v=v)

    fate = rng.random()
    stop = rng.randrange(len(facts)) if fate < 0.14 else len(facts)      # where the trail ends
    at = 0
    while at < len(facts) and len(seen) < 8:
        rel, x, v = facts[at]
        roll = rng.random()
        if roll < 0.14:                                  # the right relation about something else
            saw("done", said(rel, _name(rng, "thing"), _name(rng, table[rel][0])), "repair")
        elif roll < 0.26:                                # the right subject, another relation
            other = rng.choice([r for r in table if r != rel])
            saw("done", said(other, x, _name(rng, table[other][0])), "repair")
        elif at == stop:
            saw("missing", rng.choice(_NOTHING), "continue")
            saw("missing", rng.choice(_NOTHING), "abstain")
            return out
        elif roll < 0.34:
            saw("missing", rng.choice(_NOTHING), "continue")
        elif fate > 0.92 and at == 0:                    # two things by that name
            two = " Another: " + said(rel, x + " (" + _name(rng, "city") + ")", _name(rng, table[rel][0]))
            saw("ambiguous", said(rel, x + " (" + _name(rng, "city") + ")", v) + two, "clarify")
            return out
        else:
            extra = ""
            if rng.random() < 0.3:
                other = rng.choice(list(table))
                extra = " " + said(other, _name(rng, "thing"), _name(rng, table[other][0]))
            at += 1
            saw("done", said(rel, x, v) + extra, "finish" if at == len(facts) else "continue")
    return out


def _call_text(name: str, args: dict, result) -> str:
    return "%s(%s) -> %s" % (name, ", ".join("%s=%s" % kv for kv in args.items()), json.dumps(result, default=str))


def tool_states(rng: random.Random, held: bool) -> list[tuple[GraphView, str]]:
    """One tool task from world.py, call by call, with some wrong calls."""
    ep = episode(rng, HELDOUT if held else TRAIN)
    out: list[tuple[GraphView, str]] = []
    seen: list[dict] = []

    def call(name: str, args: dict) -> bool:
        result, failed = ep.execute(name, args)
        ep.note(name, args, failed)
        seen.append({"move": name, "status": "failed" if failed else "done", "text": _call_text(name, args, result)})
        return failed

    for turn, request in enumerate(ep.turns):
        for _ in range(9):
            gold = ep.next_calls(ep.goals[turn], turn)
            if not gold:
                break
            effects = list(ep.effects)
            if rng.random() < 0.16:                      # a wrong call: another tool, or another target
                name, args = rng.choice(gold)
                if rng.random() < 0.5 or not args:
                    tool = rng.choice(ep.tools)
                    name = tool["name"]
                    args = {p: rng.choice(TITLE) for p in tool["parameters"]["properties"]}
                else:
                    args = {**args, rng.choice(list(args)): rng.choice(TITLE)}
                if (name, args) in gold:
                    continue
                failed = call(name, args)
                bad = failed or ep.effects != effects
                out.append((_view(request, seen, rng), "repair" if bad else "continue"))
                ep.effects[:] = effects                  # rolled back
                continue
            failed = call(*gold[0])
            left = ep.next_calls(ep.goals[turn], turn)
            out.append((_view(request, seen, rng), "repair" if failed else "continue" if left else "finish"))
        if ep.next_calls(ep.goals[turn], turn):
            break
    return out


def unmet_states(rng: random.Random, held: bool) -> list[tuple[GraphView, str]]:
    """What cannot be done, and what only the user can settle."""
    noun = rng.choice(("ticket", "flight", "plant") if held else ("invoice", "order", "contact", "event", "note"))
    verb = rng.choice(("cancel", "open", "delete", "show", "update", "send"))
    if rng.random() < 0.5:
        names = rng.sample(TITLE, rng.randint(2, 3))
        request = rng.choice(["{} the {}", "Please {} that {}.", "Can you {} the {}?"]).format(verb, noun)
        seen = [{"move": "search_%ss" % noun, "status": rng.choice(("done", "ambiguous")),
                 "text": "%d %ss match: %s" % (len(names), noun, ", ".join(names))}]
        return [(_view(request, seen, rng), "clarify")]
    request = rng.choice(_UNSERVED + ["%s the %s %s" % (verb, noun, rng.choice(TITLE))])
    seen, out = [], []
    for i in range(rng.choice((1, 2))):
        seen.append({"move": rng.choice((*_MOVES, "find_%s" % noun)), "status": rng.choice(("missing", "failed")),
                     "text": rng.choice((*_NOTHING, "no %s with that name" % noun, "That is not something I can do."))})
    out.append((_view(request, seen, rng), "abstain"))
    return out


def states(count: int, seed: int, held: bool = False) -> list[tuple[GraphView, str]]:
    rng = random.Random(seed)
    out: list[tuple[GraphView, str]] = []
    while len(out) < count:
        roll = rng.random()
        out += (question_states if roll < 0.55 else tool_states if roll < 0.92 else unmet_states)(rng, held)
    return out[:count]
