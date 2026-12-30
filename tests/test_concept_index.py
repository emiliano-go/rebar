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


def test_an_index_from_before_the_version_is_rebuilt_and_can_be_forgotten(tmp_path):
    root = str(tmp_path / "index")
    path = write(tmp_path, "Notes.txt", "old words")
    concept.enqueue(root, [path]); concept.drain(root)
    for key in os.listdir(os.path.join(root, "done")):
        open(os.path.join(root, "done", key), "w").close()          # as the first version left it
    assert concept.enqueue(root, [path]) == {"queued": 1, "already": 0}
    concept.drain(root)
    for key in os.listdir(os.path.join(root, "done")):
        open(os.path.join(root, "done", key), "w").close()
    assert concept.forget(root, "notes.txt") == 1 and found(root) == []


def test_appendix_is_embedded_alongside_source_text(tmp_path):
    root = str(tmp_path / "index")
    path = write(tmp_path, "big.txt", "The source paragraph is here.")
    concept.enqueue(
        root, [path],
        appendices={path: "Document map\n\nMap paragraph is here."})
    concept.drain(root)
    texts = found(root)
    assert "The source paragraph is here." in texts
    assert "Map paragraph is here." in texts


def test_streaming_source_covers_the_whole_file_and_appendix(tmp_path):
    path = write(
        tmp_path, "big.txt",
        ("Beginning paragraph. " + ("filler words " * 80) + "\n\n") * 12
        + "Ending paragraph.\n")
    pieces = list(concept._iter_source_chunks(path, "Map appendix paragraph."))
    joined = " ".join(pieces)
    assert "Beginning paragraph." in joined
    assert "Ending paragraph." in joined
    assert "Map appendix paragraph." in joined
    assert len(pieces) > 2
    assert all(len(piece) <= concept.CHUNK for piece in pieces)


def test_a_document_without_text_is_done_and_finds_nothing(tmp_path):
    root = str(tmp_path / "index")
    concept.enqueue(root, [write(tmp_path, "empty.csv", ""), write(tmp_path, "a.txt", "one")])
    got = concept.drain(root, 20)
    assert (got["pending"], got["done"], got["failed"]) == (0, 2, 0) and found(root) == ["one"]


def test_a_job_that_fails_is_tried_once_and_waits_for_the_next_start(tmp_path, monkeypatch):
    root, tries = str(tmp_path / "index"), []

    def broken(path, appendix=None):
        tries.append(path)
        raise OSError("unreadable")
    monkeypatch.setattr(concept, "_iter_source_chunks", broken)
    concept.enqueue(root, [write(tmp_path, "a.txt", "one")])
    got = concept.drain(root, 20)
    assert len(tries) == 1 and got["pending"] == got["failed"] == 1 and not got["running"]
    concept.start(root); concept.drain(root, 20)
    assert len(tries) == 2


def test_the_worker_ends_with_its_folder(tmp_path, monkeypatch, capsys):
    import shutil
    root = str(tmp_path / "index")
    monkeypatch.setattr(concept, "_iter_source_chunks", lambda *a: iter([shutil.rmtree(root) or "text"]))
    concept.enqueue(root, [write(tmp_path, "a.txt", "one")])
    concept._WORKERS[root].join(20) if root in concept._WORKERS else None
    assert root not in concept._WORKERS and "is gone" in capsys.readouterr().err
