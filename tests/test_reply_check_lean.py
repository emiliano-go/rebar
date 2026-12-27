import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.internal.reply_check import accepts, render

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarReplyGrounding.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
LEXICON = ["you", "have", "and", "spent", "on", "the", "is", "here", "."]
HOSTILE = ["not", "9999", "Paris", "#", "#-1", "#a", "##0", "#1.5", "hereis", "You"]


def cases(n):
    rng = random.Random(7)
    for _ in range(n):
        slots = rng.randrange(0, 4)
        out = [f"#{i}" for i in range(slots)] + rng.choices(LEXICON, k=rng.randrange(0, 6))
        rng.shuffle(out)
        for _ in range(rng.choice([0, 0, 1, 2])):  # damage it the way a bad writer would
            what = rng.choice(["add", "drop", "repeat", "slot"])
            if what == "add":
                out.insert(rng.randrange(len(out) + 1), rng.choice(HOSTILE))
            elif what == "slot":
                out.insert(rng.randrange(len(out) + 1), f"#{rng.randrange(0, 9)}")
            elif out:
                at = rng.randrange(len(out))
                out.pop(at) if what == "drop" else out.insert(at, out[at])
        yield slots, out


def test_render_fills_values_and_refuses_extras():
    words = set(LEXICON)
    assert render(["4.50"], words, ["you", "spent", "#0"]) == "you spent 4.50"
    assert render(["4.50"], words, ["you", "spent", "#0", "not"]) is None
    assert render(["4.50"], words, ["you", "spent"]) is None


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_checkers_agree():
    made = list(cases(3000))
    feed = "".join(f"{' '.join(LEXICON)}\n{slots}\n{' '.join(out)}\n" for slots, out in made)
    got = subprocess.run([LEAN, "--run", str(PROOF)], input=feed, capture_output=True,
                         text=True, timeout=600, check=True).stdout.split()
    ours = [accepts(set(LEXICON), slots, out) for slots, out in made]
    assert [x == "true" for x in got] == ours
    assert 0.2 < sum(ours) / len(ours) < 0.9  # both outcomes are well exercised
