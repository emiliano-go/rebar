from training.grounded_split import (
    filter_final_rows,
    question_family,
    split_hygiene_errors,
)
from training.validate_grounded_open_data import validate_open_v3


def _row(split, domain, question, context, document):
    return {
        "question": question,
        "context": context,
        "gold_spans": [],
        "answer_type": "other",
        "domain": domain,
        "split": split,
        "source": "synthetic",
        "document_id": document,
        "template_family": question_family(question),
        "fact_key": None,
        "required_fact": {},
        "context_fact_keys": [],
        "negative": "existing_unanswerable",
    }


def test_question_family_ignores_domain_and_number_values():
    assert question_family("What did Clara carry?") == "clara carry"
    assert (question_family("Who carried 3 boxes?")
            == question_family("Who carried 7 boxes?"))


def test_split_hygiene_rejects_same_question_in_different_domains():
    ref = _row("train", "archaic", "What did Clara carry?",
               "Clara carried a letter.", "train:archaic:a")
    final = _row("final", "final_literature", "What did Clara carry?",
                 "Clara carried a parcel.", "final:final_literature:b")
    errors = split_hygiene_errors([ref, final])
    assert any("question" in error for error in errors)
    assert any("family" in error for error in errors)


def test_filter_final_rows_drops_exact_question_and_family():
    ref = [
        _row("train", "archaic", "What did Clara carry?",
             "Clara carried a letter.", "train:archaic:a"),
        _row("calib", "definition", "Where is 4 kept?",
             "Four is kept in the handbook.", "calib:definition:c"),
    ]
    final = [
        _row("final", "final_literature", "What did Clara carry?",
             "Other context.", "final:final_literature:b"),
        _row("final", "final_definition", "Where is 9 kept?",
             "Nine is kept in the handbook.", "final:final_definition:d"),
        _row("final", "final_manual", "Who repaired the lamp?",
             "Mira repaired the lamp.", "final:final_manual:e"),
    ]
    kept = filter_final_rows(final, ref)
    assert [row["question"] for row in kept] == ["Who repaired the lamp?"]


def test_filter_final_rows_allows_new_question_in_same_domain(tmp_path):
    ref = [_row("train", "manual", "Who repaired the lamp?",
                "Mira repaired the lamp.", "train:manual:e")]
    final = [_row("final", "final_manual", "Who painted the door?",
                  "Nora painted the door.", "final:final_manual:f")]
    assert filter_final_rows(final, ref) == final


def test_validator_rejects_domain_salted_family(tmp_path):
    train = _row("train", "archaic", "What did Clara carry?",
                 "Clara carried a letter.", "train:archaic:a")
    final = _row("final", "final_literature", "What did Clara carry?",
                 "Clara carried a parcel.", "final:final_literature:b")
    train["template_family"] = "archaic:clara carry"
    final["template_family"] = "final_literature:clara carry"
    path = tmp_path / "open_v3.jsonl"
    path.write_text("\n".join(__import__("json").dumps(row) for row in (train, final)) + "\n")
    result = validate_open_v3(path)
    assert result["error_count"] > 0
    assert any("canonical question family" in error for error in result["errors"])
    assert any("question" in error for error in result["errors"])
