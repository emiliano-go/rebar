"""The claims gate in Python and in Lean (proofs/RebarAttest.lean) let out the same replies."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from core_py import attest
from core_py.attest import Ledger, Piece, Read, Sum

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarAttest.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
WORDING = ["The total is", "over", "Saved to", "I found nothing like"]
SOURCES = [Read("asked", "how much did I spend at the café on friday"), Read("record", "lunch", 1), Read("record", "14", 1),
           Read("record", "30.50", 2), Read("page", "The bridge opened in 1932 after nine years of work. It is 503 m long.")]
SUMS = [Sum("work", ("14", "30.50", "+"), "44.50"), Sum("work", ("14", "30.50", "+"), "45"),
        Sum("count", ("lunch", "14"), "2"), Sum("work", ("14", "99", "*"), "1386"),
        Sum("work", ("30.50", "14", "/"), "2.18"), Sum("work", ("14", "0", "/"), "0"),
        Sum("work", ("30.50", "14", "-"), "16.5"), Sum("work", ("14", "30.50", "14", "-", "*"), "231"),
        Sum("work", ("14", "+"), "14"), Sum("work", ("14", "14"), "14"), Sum("work", ("1932", "14", "-", "503", "+"), "2,421")]


def cases(n):
    rng = random.Random(3)
    for _ in range(n):
        pieces, said = [], []
        for _ in range(rng.randrange(1, 7)):
            kind = rng.choice(["glue", "fixed", "read", "read", "worked"])
            if kind == "glue":
                text = rng.choice([" ", ". ", "\n", ", ", "x", "“"])
                pieces.append(("glue", 0, sum(map(len, said)), len(text)))
            elif kind == "fixed":
                i = rng.randrange(len(WORDING))
                text = WORDING[i]
                pieces.append(("fixed", i, 0, len(text)))
            elif kind == "worked":
                i = rng.randrange(len(SUMS))
                text = SUMS[i].shown
                pieces.append(("worked", i, 0, len(text)))
            else:
                i = rng.randrange(len(SOURCES))
                src = SOURCES[i].text
                edges = [k for k in range(len(src) + 1) if attest._edge(src, k)]
                a, b = sorted(rng.sample(edges if rng.random() < .8 else range(len(src) + 1), 2))
                if rng.random() < .3:
                    a, b = 0, len(src)
                text, how = src[a:b], "read"
                if text and rng.random() < .3:
                    text, how = attest._raise(text), "raised"
                pieces.append((how, i, a, b - a))
            said.append(text)
        reply = "".join(said)
        if rng.random() < .15:
            at = rng.randrange(len(reply) + 1)
            reply = reply[:at] + rng.choice("7xé ") + reply[at:]
        yield [Piece(*p) for p in pieces], reply


def code(text):
    return ".".join(str(ord(c)) for c in text) or "-"


def line(pieces, reply):
    def one(p):
        return {"glue": "g:" + code(reply[p.start:p.start + p.length]), "fixed": f"f:{p.ref}",
                "read": f"r:{p.ref}:{p.start}:{p.length}",
                "raised": f"R:{p.ref}:{p.start}:{p.length}", "worked": f"w:{p.ref}"}[p.kind]
    return "|".join([",".join(map(code, WORDING)), ",".join(f"{int(s.kind in attest.OWN)}:{s.row}:{code(s.text)}" for s in SOURCES),
                     ",".join(f"{s.op}:{'/'.join(map(code, s.parts))}:{code(s.shown)}" for s in SUMS),
                     ",".join(map(one, pieces)), code(reply)]) + "\n"


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_let_out_the_same_replies():
    book = Ledger(reads=SOURCES, sums=SUMS)
    made = list(cases(3000))
    got = subprocess.run([LEAN, "--run", str(PROOF)], input="".join(line(*m) for m in made), capture_output=True,
                         text=True, timeout=300, check=True).stdout.split()
    ours = [attest.valid(p, r, WORDING, book) for p, r in made]
    assert [x == "true" for x in got] == ours
    assert 0.1 < sum(ours) / len(ours) < 0.9


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_the_proof_has_no_holes():
    names = "reply_traced nothing_stitched records_not_mixed digits_traced glue_no_digit nothing_read_nothing_claimed count_exact".split()
    got = subprocess.run([LEAN, "--stdin"], input=PROOF.read_text() + "".join("\n#print axioms RebarAttest.%s" % n for n in names),
                         capture_output=True, text=True, timeout=300)
    assert got.returncode == 0, got.stdout
    said = [x for x in got.stdout.splitlines() if "axiom" in x]
    assert len(said) == len(names)
    assert not any(a not in "propext Quot.sound Classical.choice".split()
                   for x in said if "[" in x for a in x.split("[")[1].rstrip("]").split(", "))


def test_what_is_let_out_and_what_is_not():
    book = Ledger(reads=list(SOURCES), works=[SUMS[0].parts], counts=[("lunch", "14")])
    def out(reply):
        pieces, _ = attest.split(reply, tuple(WORDING), book)
        return attest.valid(pieces, reply, WORDING, book)
    assert out("The total is 44.50, over 2: lunch, 14.")
    assert out("“The bridge opened in 1932 after nine years of work.”")
    assert not out("The total is 45.50, over 2.")                       # a figure nobody worked out
    assert not out("“The bridge opened in 1933 after nine years of work.”")    # one digit changed
    assert not out("“The bridge is 503 years.”")                        # words of the page, put together anew
    assert not out("Paris is lovely.")
    assert out("Saved to lunch, 14")
    assert not out("Saved to lunch, 30.50")                             # another record's figure
    book.reads.append(Read("asked", "I am not allergic to nuts"))
    assert out("“I am not allergic to nuts”")
    assert not out("“I am allergic to nuts”")                            # a word left out of the middle


def test_the_wording_with_digits_is_known():
    """The one other place a digit may come from (`digits_traced`): examples, and a total of nothing."""
    held = [w for w in attest.wording("en") if any(c.isdigit() for c in w)]
    assert len(held) == 6, held
    assert all("for example" in w or "tell me something" in w or "**0**" in w or "100+" in w for w in held), held
