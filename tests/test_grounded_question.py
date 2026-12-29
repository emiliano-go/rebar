from organ.grounded.question import parse_question
from organ.grounded.router import answer_document_question, route_structure


def test_question_plan_typed_role_relation_and_structure_route():
    p = parse_question("Who was the father of Mira?")
    assert p.answer_type == "person" and p.answer_role == "subject"
    assert p.relation.predicate == "father"
    assert p.parse_status in {"parsed", "partial"}
    q = parse_question("How many chapters does the handbook have?")
    assert q.operation == "structure" and q.answer_type == "quantity"
    assert q.constraints.completeness == "exact_count"
    place = parse_question("Where does the obligation apply?")
    assert place.answer_type == "place" and place.constraints.required_anchors
    definition = parse_question("What is the meaning of grace?")
    assert definition.answer_type == "definition"
    assert parse_question("").parse_status == "failed"
    assert parse_question("No question marker here").parse_status == "failed"


def test_shared_structural_router_returns_derived_result_or_unsupported():
    doc = "# Handbook\n\n## Chapter 1: Start\nBody one.\n\n## Chapter 2: End\nBody two.\n"
    ok = route_structure("What is the last chapter of the handbook?", doc, "handbook.md")
    assert ok.handled and ok.result and ok.result["status"] == "done"
    assert "Chapter 2" in ok.result["value"]
    no_meta = route_structure("What is the last chapter of the handbook?", "Plain text only.", "notes.md")
    assert no_meta.handled and no_meta.result is None
    assert no_meta.unsupported_reason == "unsupported_structure"
    out = answer_document_question("What is the last chapter of the handbook?",
                                   [doc], ["handbook.md"])
    assert out["status"] == "done" and out["route"] == "structure"
