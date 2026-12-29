from organ.consumer.structured_qa import answer_structure
from organ.grounded.structure import answer_documents

DOC = """# Handbook
## Part One
### Section A
alpha text
### Section B
beta text
## Part Two
### Section C
gamma text
"""


def test_structure_counts_order_and_largest():
    for q, expected in [
        ("How many parts are in the handbook?", "2"),
        ("Which part follows Part One?", "Part Two"),
        ("What is the last part of the handbook?", "Part Two"),
        ("Which part has the most sections?", "Part One"),
    ]:
        out = answer_documents(q, DOC, "handbook.md")
        assert out and out["status"] == "done" and expected in out["value"]


def test_structure_first_last_leaf_and_missing_grouping():
    doc = "# Book One\n## Chapter 1\nFirst leaf text.\n## Chapter 2\nLast leaf text.\n"
    first = answer_documents("What is the first verse of the book?", doc, "book.md")
    last = answer_documents("What is the last verse of the book?", doc, "book.md")
    assert first and "First leaf text" in first["value"]
    assert last and "Last leaf text" in last["value"]
    # Generic routing must not invent Old/New Testament groups when absent.
    assert answer_documents("What is the last book of the Old Testament?", doc, "book.md") is None


def test_structure_property_list_and_explicit_group_counts():
    doc = """# Library
## Shelf Alpha
### Book One
alpha body
### Book Two
beta body
## Shelf Beta
### Book Three
gamma body
"""
    listed = answer_documents("Which sections are Shelf Beta?", doc, "library.md")
    assert listed and "Shelf Beta" in listed["value"]
    count = answer_documents("How many books are in Shelf Beta?", doc, "library.md")
    assert count and "1" in count["value"]
    before = answer_documents("Which book comes before Book Two?", doc, "library.md")
    assert before and "Book One" in before["value"]


def test_structure_property_filter_generalizes_from_question():
    doc = """# Manual
## Part One
### Guide A
text
### Guide B
text
## Part Two
### Reference C
text
"""
    out = answer_documents("Which parts are Part One?", doc, "manual.md")
    assert out and "Part One" in out["value"]
    assert "Part Two" not in out["value"]


def test_structure_route_wrapper_and_nonstructure_fallthrough():
    out = answer_structure("How many parts are in the handbook?", DOC, "handbook.md")
    assert out and out["status"] == "done" and "2" in out["value"]
    assert answer_structure("What does the handbook say about beta?", DOC, "handbook.md") is None
