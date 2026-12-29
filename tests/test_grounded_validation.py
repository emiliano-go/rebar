from organ.grounded.question import parse_question
from organ.grounded.validation import (
    extract_relation_frame, relation_conflicts, validate_candidate,
)


def test_parsed_relation_frame_and_disjoint_conflict():
    q = "Who was the wife of Abraham?"
    plan = parse_question(q)
    gold = "And Sarah was Abraham's wife."
    other = "And Abraham took another wife, and her name was Keturah."
    assert extract_relation_frame(q, gold, plan).parse_status == "parsed"
    conflict = relation_conflicts(q, [gold, other], plan)
    assert conflict["conflict"] and set(conflict["values"]) == {"sarah", "keturah"}


def test_quantity_completeness_and_unparsed_plan_softness():
    q = "How many sealed letters did Daniel carry?"
    plan = parse_question(q)
    good = validate_candidate(q, "Daniel carried three sealed letters.", plan=plan)
    bad = validate_candidate(q, "Daniel carried a lamp and a cloak.", plan=plan)
    assert good.checks.all_passed()
    assert not bad.checks.completeness_ok or not bad.checks.answer_type_ok
    soft = parse_question("Zorblax prefers the blue option?")
    assert soft.parse_status in {"partial", "failed"}
    out = validate_candidate("Zorblax prefers the blue option?", "Zorblax chose blue.", plan=soft)
    assert out.checks.relation_ok


def test_selection_veto_and_relation_conflict_cannot_be_overridden_by_scores():
    from organ.grounded import choose
    policy = {"weights": [1.0, 0.0, 0.0, 0.0, 2.0], "threshold": 0.5,
              "conflict_margin": 0.5, "conflict_match": 0.9}
    # High reader/verifier scores cannot rescue a non-quantity candidate.
    rows = [[2.0, 0.0, 0.0, 1.0, 2.0], [2.0, 0.0, 0.0, 1.0, 2.0]]
    selected, info = choose.select_candidates(
        "How many sealed letters did Daniel carry?", rows,
        ["Daniel carried a lamp and a cloak.", "Daniel carried a lamp."], policy,
        verifier=lambda q, ss: [9.0 for _ in ss])
    assert selected == [] and info["decision"] == "deterministic_veto"
    # Two relation-linked values with high verifier scores remain a conflict.
    q = "Who was the wife of Abraham?"
    rows = [[2.0, 0.0, 0.0, 1.0, 2.0], [2.0, 0.0, 0.0, 1.0, 2.0]]
    selected, info = choose.select_candidates(
        q, rows, ["And Sarah was Abraham's wife.",
                  "And Abraham took another wife, and her name was Keturah."],
        policy, verifier=lambda q, ss: [9.0 for _ in ss])
    assert selected == [] and info["decision"] in {"unresolved_relation_conflict", "deterministic_veto"}
