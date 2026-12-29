from organ.grounded.engine import retrieve_hits
from organ.grounded.evidence_graph import EvidenceGraph
from organ.grounded.evidence_hit import Visibility, make_hit


def test_hit_offsets_identity_and_visibility():
    h = make_hit(document_id="d1", text="alpha beta", query="alpha", channel="question", rank=2,
                 provenance=({"channel": "question", "rank": 2},))
    assert h.offsets == (0, 10) and h.visibility is Visibility.READ
    assert h.validate_against_source("alpha beta")
    unread = h.mark(Visibility.UNREAD)
    assert unread.visibility is Visibility.UNREAD and unread.passage_id == h.passage_id


def test_retrieval_preserves_channel_ranks_and_dedups_stable_identity():
    def search(query, k):
        return [("alpha one", "d1"), ("alpha two", "d1"), ("alpha one", "d1")][:k]
    hits = retrieve_hits("What is alpha?", search)
    assert hits and all(h.channel in {"anchors", "question"} for h in hits)
    assert len({h.passage_id for h in hits}) == len(hits)
    by_text = {h.text: h for h in hits}
    assert by_text["alpha one"].provenance
    assert all(h.rank >= 0 for h in hits)


def test_evidence_graph_adjacent_expansion_is_deterministic():
    a = make_hit(document_id="d", text="one", query="q", channel="c", rank=0)
    b = make_hit(document_id="d", text="two", query="q", channel="c", rank=1)
    c = make_hit(document_id="d", text="three", query="q", channel="c", rank=2)
    g = EvidenceGraph.from_hits([a, b, c])
    assert [h.text for h in g.expand([a])] == ["one", "two"]
    assert g.edges and g.edges[0][2] == "adjacent"
