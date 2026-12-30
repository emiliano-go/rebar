"""Finding a file by its description: one that fits everything is used, of several the person is asked."""
import random
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from organ.graph.which_file import Held, find, itself, mentions, nth, settle, without
from organ.internal import past_when

NOW = datetime(2026, 6, 17, 15, 0, tzinfo=timezone.utc)       # a Wednesday


def held(**days):
    return [Held(n.replace("__", "."), NOW - timedelta(days=d)) for n, d in days.items()]


FILES = held(garden_2024__txt=500, garden_2025__txt=40, boiler_manual__pdf=200, choir_budget__csv=1, trip_notes__md=1.2, lease_final__pdf=6)
TEXTS = {"garden_2024.txt": "tomatoes and beans", "garden_2025.txt": "leeks and beans", "boiler_manual.pdf": "pressure valve", "trip_notes.md": "ferry to Skye", "lease_final.pdf": "deposit and pets"}


def inside(word):
    return [n for n, t in TEXTS.items() if word in t.lower()]


@pytest.mark.parametrize("text,name", [
    ("the 2025 file", "garden_2025.txt"), ("no, it's in garden_2024.txt", "garden_2024.txt"), ("the boiler pdf", "boiler_manual.pdf"),
    ("look in the biler manual file", "boiler_manual.pdf"), ("the spreadsheet we worked on yesterday", "choir_budget.csv"), ("the file about pets", "lease_final.pdf"),
    ("the garden file with the leeks", "garden_2025.txt"), ("the pdf from last week", "lease_final.pdf"), ("trip notes", "trip_notes.md")])
def test_a_description_that_fits_one_file_finds_it(text, name):
    got = find(text, FILES, NOW, inside)
    assert got.sure and got.files == (name,), got


@pytest.mark.parametrize("text,names", [
    ("the file we worked on yesterday", {"choir_budget.csv", "trip_notes.md"}), ("the garden file", {"garden_2024.txt", "garden_2025.txt"}),
    ("one of the pdfs", {"boiler_manual.pdf", "lease_final.pdf"}), ("the file with the beans", {"garden_2024.txt", "garden_2025.txt"})])
def test_of_several_none_is_picked(text, names):
    got = find(text, FILES, NOW, inside)
    assert not got.sure and set(got.files) == names
    assert all(got.why[n] for n in got.files)           # each says why it is there


def test_a_clue_that_speaks_against_the_best_file_makes_it_a_question():
    got = find("the boiler spreadsheet", FILES, NOW, inside)
    assert not got.sure and {"boiler_manual.pdf", "choir_budget.csv"} <= set(got.files) and got.against


def test_what_tells_nothing_apart_finds_nothing():
    assert find("it is in my documents", FILES, NOW, inside).files == ()
    assert find("the zebra file", FILES, NOW, inside).files == ()
    assert mentions("the 2025 file") and mentions("that pdf") and not mentions("when does the ferry leave?")


@pytest.mark.parametrize("text,start,end", [
    ("yesterday", 16, 17), ("two days ago", 14, 16), ("on monday", 15, 16), ("last friday", 12, 13), ("this morning", 17, 17), ("a few days ago", 12, 14)])
def test_times_are_read_backwards(text, start, end):
    a, b = past_when.read(text, NOW)
    assert (a.day, b.day) == (start, end) and a <= b <= NOW


def test_no_time_named_is_no_time():
    assert past_when.read("the lease", NOW) is None and past_when.read("the 2025 file", NOW) is None


def test_one_is_picked_only_when_nothing_else_fits_as_well():
    rng = random.Random(6)
    words = "garden boiler choir trip lease menu".split()
    for _ in range(400):
        files = list({f.name: f for f in (Held("%s_%d.%s" % (rng.choice(words), rng.choice([2023, 2024, 2025]), rng.choice(["txt", "pdf", "csv"])),
                                               NOW - timedelta(days=rng.random() * 400)) for _ in range(rng.randint(1, 6)))}.values())
        text = "the %s %s" % (" ".join(rng.sample([rng.choice(words), str(rng.choice([2023, 2024, 2025])), "pdf", "from yesterday"], 2)), "file")
        got = find(text, files, NOW)
        assert set(got.files) <= {f.name for f in files}
        if got.sure:
            (one,) = got.files
            fits = lambda n: sum(n in c.fits for c in got.why[one])
            assert not got.against and all(fits(f.name) < fits(one) for f in files if f.name != one)


@pytest.mark.parametrize("text,asks", [
    ("what is the deposit in the lease file?", "what is the deposit?"), ("in the lease file, are pets allowed?", "are pets allowed?"),
    ("when does the ferry leave, in the file we worked on yesterday?", "when does the ferry leave?"), ("from lease_final.pdf, what is the deposit?", "what is the deposit?"),
    ("what pressure does the biler manual file say?", "what pressure does the file say?"), ("what is in the lease file?", "what is in the lease file?"),
    ("who wrote in the margin?", "who wrote in the margin?")])
def test_words_that_only_say_which_file_are_not_asked_again(text, asks):
    assert without(text, find(text, FILES, NOW, inside)) == asks


def test_a_word_that_stands_in_a_file_is_no_misspelt_name():
    got = find("when does it leave, in yesterday's file?", FILES, NOW, lambda w: ["trip_notes.md"] if w == "leave" else [])
    assert all(c.way != "name" for cs in got.why.values() for c in cs)


@pytest.mark.parametrize("text,at", [("the second one", 1), ("2", 1), ("the last one", 2), ("the first", 0), ("4", None), ("the 2025 one", None), ("two eggs", None), ("what is one plus two?", None)])
def test_a_place_in_the_list(text, at):
    assert nth(text, 3) == at


@pytest.mark.parametrize("text,yes", [
    ("show me the file we worked on yesterday", True), ("open the 2025 file", True), ("which file is about the ferry?", True), ("find the lease pdf", True),
    ("what is in the lease file?", False), ("what does my file say about the ferry?", False), ("what is the deposit in the lease file?", False), ("are pets allowed?", False)])
def test_the_file_or_what_stands_in_it(text, yes):
    assert itself(text, find(text, FILES, NOW, inside)) is yes


PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarWhichFile.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


@pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean is not installed")
def test_the_same_in_lean(tmp_path):
    rng, rows, want = random.Random(4), [], []
    for _ in range(400):
        clues = rng.randint(1, 3)
        strong = [rng.random() < 0.6 for _ in range(clues)]
        files = [[rng.random() < 0.6 for _ in range(clues)] for _ in range(rng.randint(1, 4))]
        got = settle(strong, files)
        want.append("none" if got is None else str(got))
        rows.append("(%s, %s)" % (str(strong).lower(), str(files).lower()))
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text() + """
def out (x : List Bool × List (List Bool)) : String :=
  match (List.range x.2.length).filter (RebarWhichFile.sure x.1 x.2) with | [] => "none" | i :: _ => toString i
""" + "".join("def c%d : List (List Bool × List (List Bool)) := [%s]\n#eval IO.println (String.intercalate \"\\n\" (c%d.map out))\n"
              % (i, ", ".join(rows[i:i + 40]), i) for i in range(0, len(rows), 40)))
    done = subprocess.run([LEAN, str(file)], capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stdout[-900:] + done.stderr[-600:]
    assert done.stdout.split() == want and 60 < want.count("none") < 340
