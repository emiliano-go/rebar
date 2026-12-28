"""The concept index drops what was edited or forgotten. The encoder is replaced; no model needed."""
import os

import numpy as np
import pytest

from organ.grounded import concept


@pytest.fixture(autouse=True)
def flat(monkeypatch):
    monkeypatch.setattr(concept, "embed", lambda name, texts, query=False: np.ones((len(texts), 4), np.float32) / 2)


def write(folder, name, text):
    path = os.path.join(folder, name)
    open(path, "w").write(text)
    return path


def found(root):
    return sorted(t for t, _ in concept.search(root, "anything", k=20))


def test_an_edited_file_replaces_its_passages(tmp_path):
    root = str(tmp_path / "index")
    path = write(tmp_path, "garden.txt", "The fig needs water.")
    concept.enqueue(root, [path]); concept.drain(root)
    write(tmp_path, "garden.txt", "A lemon took its place, and more words.")
    concept.enqueue(root, [path]); concept.drain(root)
    assert found(root) == ["A lemon took its place, and more words."]


def test_a_forgotten_file_leaves_no_vectors(tmp_path):
    root = str(tmp_path / "index")
    paths = [write(tmp_path, "a.txt", "one"), write(tmp_path, "b.txt", "two")]
    concept.enqueue(root, paths); concept.drain(root)
    assert concept.forget(root, "a.txt") == 1 and found(root) == ["two"]
    assert len(os.listdir(os.path.join(root, "vectors"))) == 1
    assert concept.forget(root) == 1 and found(root) == []


def test_the_context_is_embedded_but_the_text_stays_verbatim():
    pieces = ["The Meridian Star is a ship.", "Her home port is Vigo."]
    assert concept._in_context("ship_notes.txt", pieces)[1] == "ship notes: The Meridian Star is a ship. Her home port is Vigo."
