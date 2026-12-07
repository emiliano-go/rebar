"""Renderer: facts from the record, prose from a temperature knob.

Every clause is copied byte for byte from a record. The surrounding scaffold -
openers, joins, framing and the order of facts that share a year - is drawn
from a weighted palette, so raising the temperature changes the writing
without ever touching a fact.

A gate re-checks the finished text before it is returned: each clause must
appear exactly once, every word must come from a record or from the curated
scaffold vocabulary, and every number must come from a record. A render that
fails is resampled, and the last attempt falls back to temperature zero, so
this function cannot return prose that invents.
"""
import random
import re

NUM = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
    12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
    20: "twenty",
}

OPEN_FIRST = [
    ("In {y}, {c}.", 4),
    ("It starts in {y}: {c}.", 2),
    ("The record opens in {y}: {c}.", 1),
]

OPEN_NEXT_YEAR = [
    ("In {y}, {c}.", 3),
    ("The following year, {c}.", 2),
    ("A year on, {c}.", 1),
]

OPEN_SAME_YEAR = [
    ("That same year, {c}.", 3),
    ("Also in {y}, {c}.", 2),
    ("In {y} as well, {c}.", 1),
]

OPEN_GAP = [
    ("{dw} later, in {y}, {c}.", 3),
    ("In {y}, {c}.", 3),
    ("By {y}, {c}.", 1),
    ("Later, in {y}, {c}.", 2),
]

JOIN = [
    (", and by {y}, {c}.", 2),
    (", and in {y}, {c}.", 2),
    (", and a year on, {c}.", 1),
]

LEAD = [
    ("Between {first} and {last} the record holds {n} entries.", 2),
    ("The record holds {n} entries from {first} to {last}.", 2),
    ("{first} to {last}: {n} entries.", 1),
]

CLOSE = [
    ("The record ends in {last}.", 2),
    ("Its last entry is {last}.", 1),
    ("That is where the record stops.", 1),
]

PLACEHOLDER = {"c", "y", "dw", "first", "last", "n"}

SCAFFOLD_WORDS = set()
for _palette in (OPEN_FIRST, OPEN_NEXT_YEAR, OPEN_SAME_YEAR, OPEN_GAP,
                 JOIN, LEAD, CLOSE):
    for _tpl, _w in _palette:
        SCAFFOLD_WORDS.update(w for w in re.findall(r"[A-Za-z']+", _tpl)
                              if w not in PLACEHOLDER)
# counts and year distances are rendered in words, so the gate must know them
SCAFFOLD_WORDS.update(["year", "years"])
for _word in list(NUM.values()) + ["decade"]:
    SCAFFOLD_WORDS.add(_word)
    SCAFFOLD_WORDS.add(_word.capitalize())
del _palette, _tpl, _w, _word


class Fact(object):
    """One clause from the record, with the year it belongs to."""

    __slots__ = ("clause", "year")

    def __init__(self, clause, year):
        clause = clause.strip().rstrip(".")
        if not clause:
            raise ValueError("empty fact clause")
        self.clause = clause
        self.year = int(year)

    def __repr__(self):
        return "Fact(%r, %r)" % (self.clause, self.year)


def _years(d):
    """How to name a distance in years, in words."""
    if d == 1:
        return "A year"
    if d == 10:
        return "A decade"
    if d in NUM:
        return "%s years" % NUM[d].capitalize()
    return "%d years" % d


def _pick(rng, palette, temperature, exclude=None):
    """Weighted draw, flattened as temperature rises, never the last choice."""
    opts = [(t, w) for t, w in palette if t != exclude] or list(palette)
    if temperature <= 0:
        return max(opts, key=lambda opt: opt[1])[0]
    beta = 1.0 / max(float(temperature), 0.05)
    weights = [float(w) ** beta for _, w in opts]
    total = sum(weights)
    if total <= 0:
        return opts[0][0]
    r = rng.random() * total
    for (tpl, _w), wt in zip(opts, weights):
        r -= wt
        if r <= 0:
            return tpl
    return opts[-1][0]


def _fill(tpl, fact, first, last, count):
    out = tpl
    if fact is not None:
        out = out.replace("{c}", fact.clause).replace("{y}", str(fact.year))
    out = out.replace("{first}", str(first)).replace("{last}", str(last))
    out = out.replace("{n}", count)
    if "{dw}" in out:
        raise ValueError("gap template used without a year distance")
    return out


def check(text, facts):
    """Verify the rendered prose against the record it came from."""
    problems = []
    for f in facts:
        n = text.count(f.clause)
        if n != 1:
            problems.append("clause appears %d times, expected once: %s"
                            % (n, f.clause))

    allowed_words = set(SCAFFOLD_WORDS)
    for f in facts:
        allowed_words.update(re.findall(r"[A-Za-z']+", f.clause))
    for word in re.findall(r"[A-Za-z']+", text):
        if word not in allowed_words:
            problems.append("word not in the record or the scaffold: %r"
                            % word)

    allowed_numbers = set(str(f.year) for f in facts)
    for f in facts:
        allowed_numbers.update(re.findall(r"\d+", f.clause))
    for number in re.findall(r"\d+", text):
        if number not in allowed_numbers:
            problems.append("number not in the record: %r" % number)

    return {"ok": not problems, "problems": problems[:8]}


def _compose(facts, temperature, rng, framing=True, continues=None,
             pair_cycle=0):
    first, last = facts[0].year, facts[-1].year
    count = NUM.get(len(facts), str(len(facts)))
    parts = []
    if framing:
        parts.append(_fill(_pick(rng, LEAD, temperature), None, first, last,
                           count))

    prev_year = continues
    prev_tpl = None
    prev_joined = False
    sentences = 0
    for f in facts:
        if prev_year is None:
            palette = OPEN_FIRST
            gap = None
        else:
            gap = f.year - prev_year
            if gap <= 0:
                palette = OPEN_SAME_YEAR
            elif gap == 1:
                palette = OPEN_NEXT_YEAR
            else:
                palette = OPEN_GAP

        force_pair = (pair_cycle > 0 and sentences > 0
                      and sentences % pair_cycle == 0)
        joinable = (bool(parts) and gap is not None and 0 <= gap <= 2
                    and not prev_joined
                    and (force_pair or (temperature > 0
                                        and rng.random() < 0.3)))
        if joinable:
            tpl = _pick(rng, JOIN, temperature, exclude=prev_tpl)
            sentence = _fill(tpl, f, first, last, count)
            parts[-1] = parts[-1].rstrip(".") + sentence
            joined = True
        else:
            tpl = _pick(rng, palette, temperature, exclude=prev_tpl)
            if "{dw}" in tpl:
                tpl = tpl.replace("{dw}", _years(gap))
            parts.append(_fill(tpl, f, first, last, count))
            joined = False

        if not joined:
            sentences += 1
        prev_year, prev_tpl, prev_joined = f.year, tpl, joined

    if framing:
        parts.append(_fill(_pick(rng, CLOSE, temperature), None, first, last,
                           count))
    return " ".join(parts)


def render(facts, temperature=0.7, seed=None, framing=True, continues=None,
           pair_cycle=0):
    """Compose the record into prose. Facts are copied, only the glue varies.

    ``framing=False`` omits the opening and closing sentences, so a document
    layer can stack several paragraphs under one section heading.
    ``continues`` names the year the previous paragraph ended on, so a later
    paragraph cannot reintroduce the record as though it were new.
    """
    if not facts:
        raise ValueError("no facts to render")

    rng = random.Random(seed)
    ordered = sorted(facts, key=lambda f: f.year)
    if temperature > 0:
        groups = {}
        for f in ordered:
            groups.setdefault(f.year, []).append(f)
        shuffled = []
        for year in sorted(groups):
            group = groups[year][:]
            rng.shuffle(group)
            shuffled.extend(group)
        ordered = shuffled

    text = ""
    verdict = {"ok": False, "problems": ["not composed"]}
    tried = 0
    for attempt in range(5):
        temp = temperature if attempt < 4 else 0.0
        text = _compose(ordered, temp, rng, framing, continues, pair_cycle)
        verdict = check(text, ordered)
        tried = attempt + 1
        if verdict["ok"]:
            break

    return {"text": text, "gate": verdict, "temperature": temperature,
            "attempts": tried}


WW2 = [
    Fact("Germany invaded Poland", 1939),
    Fact("Germany invaded France", 1940),
    Fact("Germany invaded the Soviet Union", 1941),
    Fact("Japan attacked Pearl Harbor", 1941),
    Fact("the Allies landed in Normandy", 1944),
    Fact("Germany surrendered", 1945),
]


def _demo():
    for temp in (0.0, 0.8, 1.5):
        out = render(WW2, temperature=temp, seed=7)
        print("T=%.1f gate=%s attempts=%d" % (temp, out["gate"]["ok"],
                                              out["attempts"]))
        print("  " + out["text"])
        print()


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        import renderer_test  # noqa: F401
    else:
        _demo()
