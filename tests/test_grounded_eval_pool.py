from training.eval_production_grounded import build_pool


def _row(question, context, gold, required_gold=None, negative=None):
    row = {
        "question": question,
        "context": context,
        "gold_spans": [{"text": gold}] if gold else [],
        "required_fact": {"gold": required_gold} if required_gold else None,
    }
    if negative:
        row["negative"] = negative
    return row


def test_unanswerable_pool_does_not_add_neighbor_answering_documents():
    target = "Section 57 provides that Arthur must preserve records."
    neighbor = "Section 7 provides that George must preserve documents."
    rows = [
        _row("Which section provides this requirement?", target, None,
             required_gold=neighbor,
             negative="cross_context_fact_key"),
        _row("Who does the obligation apply to?", neighbor, "George"),
    ]
    pool = build_pool(rows, 0)
    assert pool == [rows[0]]
    assert neighbor not in " ".join(str(doc.get("context") or "") for doc in pool)


def test_answerable_pool_keeps_deterministic_distractors():
    rows = [
        _row("Who worked at the north office?", "Mira worked at the north office.", "Mira"),
        _row("Where is the workshop?", "The workshop is at the south office.", "south office"),
        _row("Who carried the letters?", "Nora carried the letters.", "Nora"),
    ]
    pool = build_pool(rows, 0)
    assert pool == [rows[0], rows[1], rows[2]]
