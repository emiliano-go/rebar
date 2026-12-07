"""Renderer tests: facts are copied, only the glue answers to temperature."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import renderer

fails = []
checks = [0]


def chk(name, cond, extra=""):
    checks[0] += 1
    print(("PASS " if cond else "FAIL ") + name + (("  " + extra) if extra and not cond else ""))
    if not cond:
        fails.append(name)


def body(out):
    return out["text"]


# 1. temperature zero is deterministic, whatever the seed
a = body(renderer.render(renderer.WW2, temperature=0.0, seed=1))
b = body(renderer.render(renderer.WW2, temperature=0.0, seed=2))
chk("temperature 0 is deterministic across seeds", a == b)

# 2. every render keeps all six clauses exactly once
texts = []
for seed in range(12):
    out = renderer.render(renderer.WW2, temperature=1.5, seed=seed)
    texts.append(body(out))
    chk("T=1.5 seed %d passes the fidelity gate" % seed, out["gate"]["ok"],
        str(out["gate"]["problems"]))
    for fact in renderer.WW2:
        chk("seed %d keeps %r once" % (seed, fact.clause),
            body(out).count(fact.clause) == 1)

# 3. raising the temperature actually changes the prose
chk("temperature produces variety", len(set(texts)) >= 4,
    "%d distinct of 12" % len(set(texts)))

# 4. same-year facts get reordered
orders = set()
for seed in range(12):
    t = body(renderer.render(renderer.WW2, temperature=1.5, seed=seed))
    orders.add(t.index("Japan attacked Pearl Harbor")
               < t.index("Germany invaded the Soviet Union"))
chk("same-year facts are reordered", len(orders) == 2)

# 5. the gate rejects an invented word
clean = renderer.render(renderer.WW2, temperature=0.0)["text"]
bad = clean.replace("Germany surrendered", "Analysts concluded Germany surrendered")
verdict = renderer.check(bad, renderer.WW2)
chk("gate rejects an invented word", not verdict["ok"],
    str(verdict["problems"]))

# 6. the gate rejects a changed year
bad = clean.replace("1945", "1938")
verdict = renderer.check(bad, renderer.WW2)
chk("gate rejects a number not in the record", not verdict["ok"],
    str(verdict["problems"]))

# 7. the gate rejects a dropped clause
verdict = renderer.check(clean.replace("Japan attacked Pearl Harbor. ", ""),
                         renderer.WW2)
chk("gate rejects a dropped clause", not verdict["ok"],
    str(verdict["problems"]))

# 8. the gate rejects a duplicated clause
verdict = renderer.check(clean + " " + renderer.WW2[0].clause + ".",
                         renderer.WW2)
chk("gate rejects a duplicated clause", not verdict["ok"],
    str(verdict["problems"]))

# 9. a record with one fact still renders
one = renderer.render([renderer.Fact("the council met", 1975)],
                      temperature=1.0, seed=3)
chk("single-fact record renders", one["gate"]["ok"], str(one["gate"]))

# 10. an empty record is refused rather than faked
try:
    renderer.render([], temperature=0.5)
    chk("empty record raises", False)
except ValueError:
    chk("empty record raises", True)

print()
if fails:
    print("RENDERER-TEST-FAIL %d: %s" % (len(fails), "; ".join(fails[:6])))
    sys.exit(1)
print("RENDERER-TEST-DONE %d/%d" % (checks[0] - len(fails), checks[0]))
