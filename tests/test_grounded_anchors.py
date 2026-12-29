from organ.grounded.engine import (
    _context_map_body,
    anchors,
    deterministic_expansions,
    retrieve,
)


def test_names_codes_and_quotes_are_anchors():
    assert anchors("Which port does the Badife daemon listen on?") == "Badife"
    assert anchors('What does "sealed lot" mean in order B22 for jdbcSession?') == "sealed lot B22 jdbcSession"
    assert anchors("how many days are left?") == ""


def test_anchored_hits_come_first_and_once():
    hits = {"Zed": [("z", "a.txt")], "Where is Zed?": [("x", "b.txt"), ("z", "a.txt")]}
    assert retrieve("Where is Zed?", lambda q, k: hits[q]) == [("z", "a.txt"), ("x", "b.txt")]


def test_relation_expansion_is_deterministic_and_generic():
    q = "Who was the father of David?"
    out = deterministic_expansions(q)
    assert out and any("David" in x and "son" in x for x in out)
    assert deterministic_expansions("Where is Zed?") == []


def test_retrieve_uses_deeper_channels_and_can_fuse_late_concept_hit():
    question = "Who was the father of David?"
    word_hits = [(f"w{i}", "doc.md") for i in range(16)]
    late = ("gold ith late concept", "doc.md")
    concept_hits = [(f"c{i}", "doc.md") for i in range(14)] + [late]
    seen = {}

    def search(q, k):
        seen[q] = k
        return word_hits if q != anchors(question) else []

    out = retrieve(question, search, k=8, concept=lambda q, k: concept_hits)
    assert seen[question] >= 16
    assert late in out


def test_generated_document_map_is_not_evidence_text():
    assert _context_map_body("Document map\n\nDocument scan: 10 bytes")
    assert _context_map_body("The last paragraph begins: some generated map")
    assert not _context_map_body("Document map is a useful reference book.")
    assert not _context_map_body("The last paragraph begins the chapter.")
