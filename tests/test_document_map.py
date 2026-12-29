"""Synthetic tests for the layout-agnostic document map."""
from __future__ import annotations

import os

from organ.document_map import build_document_map


def test_plain_text_without_headings_gets_counts_and_first_last():
    text = ("Alpha one sentence.\nBeta two sentence.\n\n"
            "Gamma three sentence.\nDelta last sentence.\n") * 80
    out = build_document_map(text).decode("latin-1")
    assert "Document map" in out
    assert "lines" in out and "paragraphs" in out
    assert "The first non-empty line reads: Alpha one sentence." in out
    assert "The last non-empty line reads: Delta last sentence." in out
    assert "The first sentence is: Alpha one sentence." in out
    assert "The last sentence is: Delta last sentence." in out


def test_generic_label_patterns_work_without_markdown_or_hardcoded_words():
    lines = ["# not required, this is plain text", ""]
    for i in range(1, 4):
        lines += [f"Chapter {i}", "", f"Body sentence number {i}."]
    lines += ["", "## Second kind", "", "Section A", "", "Section B"]
    text = "\n".join(lines)
    out = build_document_map(text).decode("latin-1")
    assert "Short label pattern 'chapter {n}' occurred 3 times" in out
    assert "Short label pattern 'section {n}'" not in out
    assert "section a" in out.lower()


def test_list_items_are_counted_with_first_and_last():
    text = "\n".join(f"{i}. item number {i}." for i in range(1, 5))
    out = build_document_map(text).decode("latin-1")
    assert "There are 4 list items." in out
    assert "The first list item is: 1. item number 1." in out
    assert "The last list item is: 4. item number 4." in out


def test_bounded_map_for_large_multiline_text():
    chunk = ("This is a plain sentence about a long document. " * 20 + "\n") * 50
    text = chunk * 40  # roughly 2 MB, no markdown headings
    out = build_document_map(text)
    assert len(out) <= 64_000
    decoded = out.decode("latin-1")
    assert "Document map" in decoded
    assert "The first non-empty line reads:" in decoded
    assert "The last sentence is:" in decoded


def test_plain_text_file_over_64mb_streams_without_read_cap(tmp_path):
    from organ.consumer import ingest
    from organ.document_map import build_document_map_file
    path = tmp_path / "huge.txt"
    block = "This is a plain sentence in a huge text file.\n" * 1000
    with open(path, "w") as handle:
        for _ in range(1500):
            handle.write(block)
    assert os.path.getsize(path) > 64 * 1024 * 1024
    assert ingest.is_large_text(str(path))
    total = 0
    largest = 0
    for chunk in ingest._stream_text_chunks(str(path), chunk_size=1024 * 1024):
        total += len(chunk)
        largest = max(largest, len(chunk))
    assert total == os.path.getsize(path)
    assert largest <= 2 * 1024 * 1024
    summary = build_document_map_file(str(path))
    assert len(summary) <= 64_000


def test_long_single_line_keeps_full_statistics():
    text = "word " * 2000
    out = build_document_map(text).decode("latin-1")
    assert "Document scan:" in out
    assert "1 lines" in out
    assert "about 2000 words" in out
