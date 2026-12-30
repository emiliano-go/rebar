"""An "and" inside a name, or before one last word, does not cut a request in two, and no word is lost."""
import random
import re

import pytest

from organ.internal import goals


@pytest.mark.parametrize("text,parts", [
    ("paid 20 for rope at Hill and Daughters", 1), ("dinner with Ines and Paulo on sunday at 8", 1), ("buy rope and tape", 1),
    ("Ines on Friday and Paulo on Monday", 2), ("pay the rent and call the bank", 2), ("call Ines and I will pay the rent", 2),
    ("paid 5 for tape and then call Ines", 2)])
def test_where_a_request_is_cut(text, parts):
    assert len(goals.split(text)) == parts


def test_no_word_is_lost():
    rng, words = random.Random(5), "rope tape Hill Ines pay call 7 the garden monday Sons".split()
    for _ in range(500):
        text = " and ".join(" ".join(rng.choice(words) for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(2, 4)))
        got = re.findall(r"\w+", " ".join(goals.split(text)))
        lost = [w for w in re.findall(r"\w+", text) if w != "and" and w not in got]
        assert not lost, (text, goals.split(text))
