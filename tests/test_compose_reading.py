"""How organ.graph.compose puts a message together, with a stand-in for the head that answers from a scene.

What is tested is the walk and the proof, for any scene; whether the head reads well is the exam's
question (training/understand/compose_exam.py)."""
import random

import numpy as np
import pytest

from organ.graph import compose, meaning


class Head:
    """Knows the scene, and answers the questions compose asks about it."""

    def __init__(self, scene, blind=()):
        self.scene, self.blind = scene, blind       # blind: parts it cannot find

    def answer(self, question):
        names = [n for n, _, _ in self.scene]
        if question == meaning.first():
            return names[0]
        for i, (name, _, parts) in enumerate(self.scene):
            if question == meaning.following(name):
                return names[i + 1] if i + 1 < len(names) else ""
            for role in meaning.ROLE:
                if question == meaning.said_of(name, role):
                    return "" if parts.get(role) in self.blind else parts.get(role, "")
            if question in [meaning.link(p) for p in parts.values()]:
                return name
        return ""

    def spans(self, questions, texts):
        start, end, offsets = [], [], []
        for q, text in zip(questions, texts):
            at = [(0, 0)] + [(i, i + 1) for i in range(len(text))]
            s, e = np.zeros(len(at)), np.zeros(len(at))
            said = self.answer(q)
            a = text.find(said) + 1 if said else 0
            s[a] = e[a + len(said) - 1 if said else 0] = 9
            start.append(s), end.append(e), offsets.append(at)
        return start, end, offsets, None

    def scores(self, texts, options):
        part = texts[0].split('"')[1]
        want = next(status if part == name else role for name, status, parts in self.scene
                    for role, p in [("", name), *parts.items()] if p == part)
        described = {**meaning.STATUS, **meaning.ROLE}[want]
        return np.array([9.0 if o == described else 0.0 for o in options])


def scene(seed):
    rng = random.Random(seed)
    things = rng.sample(["kiwis", "lamp", "vet", "tyres", "choir", "paint"], rng.randint(1, 3))
    figures = iter(rng.sample(range(100, 999), 12))
    out = [(t, rng.choice(list(meaning.STATUS)), {r: "%d" % next(figures) for r in rng.sample(["paid", "many", "mark"], rng.randint(1, 2))})
           for t in things]
    return out, " / ".join("%s %s" % (t, " ".join(p.values())) for t, _, p in out)




@pytest.mark.parametrize("seed", range(12))
def test_every_thing_gets_its_own_parts(seed):
    told, text = scene(seed)
    got = compose.read(Head(told), text)
    assert [(t.name, t.status, t.parts) for t in got] == told
    assert compose.unread(text, got) == []


@pytest.mark.parametrize("seed", range(12))
def test_a_part_the_head_misses_is_reported_not_dropped(seed):
    told, text = scene(seed)
    lost = next(iter(told[-1][2].values()))
    assert compose.unread(text, compose.read(Head(told, blind=(lost,)), text)) == [lost]
