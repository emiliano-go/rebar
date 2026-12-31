"""Differential test: Python promotion rule and the Lean proof twin."""
from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from organ.handwriting.personal import holdout_disjoint, holdout_partition
from organ.handwriting.promotion import should_promote

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarPersonalModelPromotion.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_promotion_agree_and_proof_compiles():
    subprocess.run([LEAN, str(PROOF)], check=True, timeout=300)
    rng = random.Random(17)
    cases = []
    for _ in range(300):
        old_held_total = rng.randint(1, 50)
        new_held_total = rng.randint(1, 50)
        old_printed_total = rng.randint(1, 30)
        new_printed_total = rng.randint(1, 30)
        cases.append(
            (
                rng.randint(0, old_held_total),
                old_held_total,
                rng.randint(0, new_held_total),
                new_held_total,
                rng.randint(0, old_printed_total),
                old_printed_total,
                rng.randint(0, new_printed_total),
                new_printed_total,
            )
        )
    # Make sure both branches and the boundary equalities occur.
    cases += [
        (5, 10, 4, 10, 5, 10, 5, 10),
        (5, 10, 6, 10, 5, 10, 5, 10),
        (5, 10, 4, 10, 5, 10, 6, 10),
        (5, 10, 4, 10, 5, 10, 4, 10),
    ]
    feed = "".join("\t".join(str(x) for x in case) + "\n" for case in cases)
    got = subprocess.run(
        [LEAN, "--run", str(PROOF)],
        input=feed,
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    ).stdout.split()
    assert len(got) == len(cases)
    ours = [
        should_promote((case[0], case[1]), (case[2], case[3]), (case[4], case[5]), (case[6], case[7]))
        for case in cases
    ]
    assert [value == "true" for value in got] == ours
    assert any(ours) and not all(ours)


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_the_same_lines_are_held_back_in_lean(tmp_path):
    from organ.handwriting.personal import held_back

    file = tmp_path / "Held.lean"
    file.write_text(PROOF.read_text() + "\n#eval RebarPersonalPromotion.judged 60\n")
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-600:]
    assert done.stdout.strip().splitlines()[-1] == str([n for n in range(60) if held_back(n)])


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_python_and_lean_holdout_partition_agree():
    subprocess.run([LEAN, str(PROOF)], check=True, timeout=300)
    rng = random.Random(23)
    lines = [f"p{i}:{j}" for i in range(12) for j in range(4)]
    cases = []
    for _ in range(80):
        held = rng.sample(lines, rng.randint(0, min(8, len(lines))))
        marked = rng.sample(lines, rng.randint(0, len(lines)))
        cases.append((held, marked))
    feed = []
    for held, marked in cases:
        train, _evaluation = holdout_partition(marked, held)
        feed.append(
            "D\t" + ",".join(train) + "\t" + ",".join(held) + "\n"
        )
        feed.append(
            "K\t" + ",".join(held) + "\t" + ",".join(marked) + "\n"
        )
    got = subprocess.run(
        [LEAN, "--run", str(PROOF)],
        input="".join(feed),
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    ).stdout.splitlines()
    assert len(got) == 2 * len(cases)
    for index, (held, marked) in enumerate(cases):
        disjoint, partitioned = got[2 * index], got[2 * index + 1]
        train, evaluation = holdout_partition(marked, held)
        assert disjoint == str(holdout_disjoint(train, held)).lower()
        assert partitioned == ",".join(train)
        assert not (set(train) & set(evaluation))
        assert sorted(train + evaluation) == sorted(marked)
