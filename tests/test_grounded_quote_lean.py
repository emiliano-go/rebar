import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.grounded.quote import accept, answer, reply, spans

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarGroundedQuote.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
ALPHABET = ["a", "b", "not", " ", " ", ".", ".", "!", "?", "\n", "3", "Dr", "ñ"]


def texts(n):
    rng = random.Random(11)
    for _ in range(n):
        yield "".join(rng.choices(ALPHABET, k=rng.randrange(1, 14)))


def test_a_model_that_returns_anything_shows_only_source_sentences():
    rng = random.Random(3)
    for source in texts(3000):
        said = "".join(rng.choices("0123456789,NOE -abc", k=8))
        for n, line in answer("q", [source], lambda *_: said):
            at = source.find(line)
            assert n == 0 and line and at >= 0


def test_hostile_spans_are_refused():
    source = "The rent is not due. Pay 5.50 now."
    assert not accept(source, source.index("due"), 4)      # starts inside a sentence
    assert not accept(source, 0, len("The rent is"))       # cut before "not"
    assert not accept(source, source.index("50"), 7)       # starts inside a number
    assert reply([source], spans([source]), [99, -1]) == []


def test_soft_wrapped_prose_is_one_sentence_but_paragraphs_are_split():
    source = "The first sentence wraps across a soft\nline and ends here. The next stays whole.\n\nNew paragraph."
    found = [source[s.start:s.start + s.length] for s in spans([source])]
    assert "The first sentence wraps across a soft\nline and ends here." in found
    assert "The next stays whole." in found
    assert "New paragraph." in found


def test_markdown_headings_are_not_candidate_sentences():
    source = "### Section\n#### 20:24\nBut Thomas was not with them.\n"
    found = [source[s.start:s.start + s.length] for s in spans([source])]
    assert found == ["But Thomas was not with them."]


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_checkers_agree():
    rng = random.Random(5)
    made = []
    for source in texts(1500):
        for _ in range(8):
            made.append((rng.randrange(0, len(source) + 2), rng.randrange(0, len(source) + 2), source))
        made += [(s.start, s.length, source) for s in spans([source])]
    feed = "".join(f"{a}\t{b}\t{s.replace(chr(10), '~')}\n" for a, b, s in made)
    got = subprocess.run([LEAN, "--run", str(PROOF)], input=feed, capture_output=True,
                         text=True, timeout=900, check=True).stdout.split()
    ours = [accept(s, a, b) for a, b, s in made]
    assert [x == "true" for x in got] == ours
    assert 0.02 < sum(ours) / len(ours) < 0.9


def test_a_referring_sentence_is_quoted_with_what_it_refers_to():
    from organ.grounded.reply import with_referent
    doc = "Order B22 was placed by Ines. It arrives on Friday. The courier is Ken."
    (text,) = with_referent(doc, ["It arrives on Friday."], 0)
    assert text == "Order B22 was placed by Ines. It arrives on Friday."
    assert accept(doc, doc.index(text), len(text))


def test_sums_are_only_done_when_unambiguous():
    from organ.grounded.compute import compute
    doc = "Invoice 4471 is for 312 euros. 280 euros were paid on 3 March."
    assert compute("What is still owed on invoice 4471?", [doc])[1] == 32
    assert compute("What is still owed on invoice 4471?", [doc, "Invoice 4471 copy: 99 euros."]) is None
    assert compute("What is still owed on invoice 9?", [doc]) is None
