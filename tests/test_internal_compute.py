"""Tests for organ.internal.compute (M1): safe arithmetic, units, dates, adversarial input."""

import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.store import EvidenceStore
from organ.internal.compute import PARAMETERS, calculator_operations, evaluate


def num(name, value, unit="", source="ev_1"):
    return {"name": name, "kind": "number", "value": value, "unit": unit, "source": source}


def day(name, iso, source="ev_9"):
    return {"name": name, "kind": "date", "value": iso, "unit": "", "source": source}


def ok_value(result):
    assert result.status == "done", (result.status, result.reason)
    assert result.reason == ""
    return result.value


def refused(result, status, reason):
    assert (result.status, result.reason) == (status, reason)
    assert result.value is None
    assert result.evidence == ()


OPS = [num("price", 2.5, "USD", "ev_a"), num("qty", 4, "", "ev_b"),
       num("fee", 3, "USD", "ev_c"), num("kg", 7, "kg", "ev_d")]


def test_operation_metadata_is_read_only_and_strict():
    (op,) = calculator_operations()
    assert isinstance(op, Operation)
    assert op.name == "M1_calculate"
    assert op.access == "read"
    assert op.producer == "organ.internal.compute"
    assert PARAMETERS["additionalProperties"] is False
    assert set(PARAMETERS["required"]) == {"expression", "operands"}


def test_basic_exact_arithmetic_and_precedence():
    value = ok_value(evaluate("1 + 2 * 3", []))
    assert value == {"kind": "number", "value": 7, "exact": "7", "unit": ""}
    assert ok_value(evaluate("(1 + 2) * 3", []))["value"] == 9
    assert ok_value(evaluate("2 ** 10", []))["value"] == 1024
    assert ok_value(evaluate("-(2 ** 3)", []))["value"] == -8


def test_decimal_literals_are_exact_not_binary_float():
    value = ok_value(evaluate("0.1 + 0.2", []))
    assert value["exact"] == "3/10"
    assert value["value"] == 0.3


def test_thirds_stay_exact_in_the_exact_field():
    value = ok_value(evaluate("1/3 + 1/3", []))
    assert value["exact"] == "2/3"


def test_operand_values_and_provenance_flow_into_evidence():
    result = evaluate("price * qty", OPS)
    value = ok_value(result)
    assert value == {"kind": "number", "value": 10, "exact": "10", "unit": "USD"}
    ((kind, item, source),) = result.evidence
    assert kind == "number" and item == value
    assert source["operands"] == {"price": {"source": "ev_a", "kind": "number", "unit": "USD"},
                                  "qty": {"source": "ev_b", "kind": "number", "unit": ""}}


def test_unused_operands_do_not_appear_in_provenance():
    result = evaluate("qty + 1", OPS)
    assert set(result.evidence[0][2]["operands"]) == {"qty"}


def test_same_units_add_and_keep_unit():
    assert ok_value(evaluate("price + fee", OPS))["unit"] == "USD"


def test_mixed_units_refuse_for_add_and_subtract():
    refused(evaluate("price + kg", OPS), "failed", "mixed_units")
    refused(evaluate("kg - price", OPS), "failed", "mixed_units")


def test_dimensionless_number_scales_a_unit():
    value = ok_value(evaluate("price * qty", OPS))
    assert value["unit"] == "USD"
    assert ok_value(evaluate("qty * price", OPS))["unit"] == "USD"


def test_two_units_multiplied_refuse():
    refused(evaluate("price * kg", OPS), "failed", "unit_combination_unsupported")


def test_division_by_same_unit_is_dimensionless():
    value = ok_value(evaluate("fee / price", OPS))
    assert value["unit"] == "" and value["exact"] == "6/5"


def test_division_by_unit_from_unitless_refuses():
    refused(evaluate("qty / fee", OPS), "failed", "unit_combination_unsupported")


def test_division_of_different_units_refuses():
    refused(evaluate("kg / price", OPS), "failed", "mixed_units")


def test_power_needs_dimensionless_integer_exponent():
    refused(evaluate("price ** 2", OPS), "failed", "unit_combination_unsupported")
    refused(evaluate("qty ** 0.5", OPS), "failed", "invalid_exponent")
    refused(evaluate("qty ** fee", OPS), "failed", "invalid_exponent")


def test_negative_power_is_exact_and_zero_base_refuses():
    assert ok_value(evaluate("qty ** -2", OPS))["exact"] == "1/16"
    refused(evaluate("(qty - qty) ** -1", OPS), "failed", "division_by_zero")


def test_division_by_zero_refuses():
    refused(evaluate("qty / (qty - 4)", OPS), "failed", "division_by_zero")


def test_date_minus_date_gives_days():
    ops = [day("start", "2026-12-27"), day("end", "2027-01-05")]
    value = ok_value(evaluate("end - start", ops))
    assert value == {"kind": "number", "value": 9, "exact": "9", "unit": "day"}


def test_date_plus_and_minus_day_counts():
    ops = [day("d", "2026-12-27"), num("n", 7, "day")]
    assert ok_value(evaluate("d + n", ops)) == {"kind": "date", "value": "2027-01-03",
                                                "unit": ""}
    assert ok_value(evaluate("n + d", ops))["value"] == "2027-01-03"
    assert ok_value(evaluate("d - n", ops))["value"] == "2026-12-20"


def test_date_crossing_leap_day():
    ops = [day("d", "2028-02-28"), num("n", 1, "day")]
    assert ok_value(evaluate("d + n", ops))["value"] == "2028-02-29"


def test_bare_number_offset_on_date_is_ambiguous_not_guessed():
    ops = [day("d", "2026-12-27"), num("n", 7)]
    refused(evaluate("d + n", ops), "ambiguous", "unit_required")


def test_non_day_unit_offset_on_date_refuses():
    ops = [day("d", "2026-12-27"), num("n", 2, "week")]
    refused(evaluate("d + n", ops), "failed", "unsupported_date_unit")


def test_fractional_day_offset_refuses():
    ops = [day("d", "2026-12-27"), num("n", 1.5, "day")]
    refused(evaluate("d + n", ops), "failed", "fractional_days")


def test_date_arithmetic_out_of_range_refuses():
    ops = [day("d", "9999-12-31"), num("n", 1, "day")]
    refused(evaluate("d + n", ops), "failed", "date_out_of_range")


@pytest.mark.parametrize("expression", [
    "d + d", "d * 2", "2 * d", "d / 2", "-d", "d * d", "2 - d"])
def test_unsupported_date_operations_refuse(expression):
    ops = [day("d", "2026-12-27"), num("n", 2, "day")]
    refused(evaluate(expression, ops), "failed", "unsupported_date_operation")


# --- adversarial expressions: none of these may be executed -------------------------------

@pytest.mark.parametrize("expression", [
    "__import__('os').system('true')",
    "open('/etc/passwd')",
    "price.real",
    "qty[0]",
    "[qty]",
    "{qty: 1}",
    "(lambda: 1)()",
    "[x for x in range(3)]",
    "qty if qty else fee",
    "qty < fee",
    "qty and fee",
    "not qty",
    "(y := 3)",
    "f'{qty}'",
    "qty % 3",
    "qty // 3",
    "qty << 1",
    "qty & 1",
    "~qty",
    "'abc'",
    "b'x'",
    "None",
    "True",
    "1j",
    "...",
    "*qty",
])
def test_disallowed_syntax_is_refused_without_running(expression):
    result = evaluate(expression, OPS)
    assert result.status in ("failed", "missing")
    assert result.reason in ("unsupported_syntax", "unsupported_literal", "syntax_error")
    assert result.value is None


def test_unknown_names_are_missing_not_resolved_from_python_globals():
    refused(evaluate("__builtins__", OPS), "missing", "unknown_operand")
    refused(evaluate("math", OPS), "missing", "unknown_operand")
    refused(evaluate("qty + nope", OPS), "missing", "unknown_operand")


def test_non_finite_literals_and_values_refuse():
    refused(evaluate("1e999", []), "failed", "non_finite_value")
    refused(evaluate("1e999 * 0", []), "failed", "non_finite_value")
    refused(evaluate("x", [num("x", float("inf"))]), "failed", "non_finite_value")
    refused(evaluate("x", [num("x", float("nan"))]), "failed", "non_finite_value")


def test_huge_exponent_and_exponent_towers_refuse_before_computing():
    refused(evaluate("9 ** 9 ** 9", []), "failed", "invalid_exponent")
    refused(evaluate("2 ** 100000000", []), "failed", "invalid_exponent")
    refused(evaluate("2 ** -100000000", []), "failed", "invalid_exponent")


def test_bit_growth_is_capped():
    big = "((2 ** 64) ** 60)"  # 3841 bits, the largest power the exponent cap allows here
    refused(evaluate(f"{big} * {big}", []), "failed", "result_too_large")
    refused(evaluate(big, []), "failed", "result_out_of_float_range")
    assert ok_value(evaluate("((2 ** 64) ** 2)", []))["exact"] == str(2 ** 128)
    refused(evaluate("(2 ** 60) ** (2 ** 6)", []), "failed", "result_out_of_float_range")
    refused(evaluate(f"{big} ** 2", []), "failed", "result_too_large")
    refused(evaluate("(2 ** 1000)", []), "failed", "invalid_exponent")


def test_long_integer_literal_within_the_expression_limit_evaluates():
    # 301 characters is the longest literal the expression limit allows, and it fits the cap.
    assert ok_value(evaluate("1" + "0" * 300, []))["value"] == 1e300


def test_result_beyond_float_range_refuses_instead_of_inf():
    refused(evaluate("(10 ** 60) ** 6 + 1", []), "failed", "result_out_of_float_range")


def test_expression_length_and_complexity_limits():
    refused(evaluate("1+" * 300 + "1", []), "failed", "expression_too_long")
    refused(evaluate("+".join(["1"] * 100), []), "failed", "expression_too_complex")
    # Nesting is bounded by the length limit (2 characters per level), so deep parentheses
    # stay within the parser's own limit and evaluate normally.
    assert ok_value(evaluate("(" * 199 + "1" + ")" * 199, []))["value"] == 1


def test_null_bytes_and_empty_expressions_refuse():
    refused(evaluate("1\x00", []), "failed", "invalid_expression")
    refused(evaluate("", []), "failed", "empty_expression")
    refused(evaluate("   \t ", []), "failed", "empty_expression")


def test_syntax_error_is_refused():
    refused(evaluate("1 +", []), "failed", "syntax_error")
    refused(evaluate("1 2", []), "failed", "syntax_error")


def test_non_string_expression_refuses_as_wrong_type():
    refused(evaluate(42, []), "failed", "wrong_type")
    refused(evaluate(None, []), "failed", "wrong_type")


# --- operand validation -------------------------------------------------------------------

@pytest.mark.parametrize("operand, reason", [
    (num("x", True), "wrong_type"),
    (num("x", "5"), "wrong_type"),
    (num("x", [5]), "wrong_type"),
    (num("x", None), "wrong_type"),
    (num("x", 1, "US$"), "invalid_unit"),
    (num("x", 1, "usdollarsandcents"), "invalid_unit"),
    (num("x", 1, "kg/m"), "invalid_unit"),
    (num("x", 1, "", ""), "empty_source"),
    (num("x", 1, "", "   "), "empty_source"),
    (num("x", 1, "", "ev_1") | {"kind": "text"}, "unknown_kind"),
    (num("1x", 1), "invalid_operand_name"),
    (num("import", 1), "invalid_operand_name"),
    (num("", 1), "invalid_operand_name"),
    (day("x", "2026-02-30"), "invalid_date"),
    (day("x", "2026-1-5"), "invalid_date"),
    (day("x", "20261227"), "invalid_date"),
    (day("x", "tomorrow"), "invalid_date"),
    (day("x", "2026-12-27T00:00"), "invalid_date"),
    (day("x", "2026-12-27") | {"unit": "day"}, "unsupported_date_unit"),
    ({"name": "x", "kind": "date", "value": 20261227, "unit": "", "source": "e"},
     "invalid_date"),
])
def test_bad_operands_are_refused(operand, reason):
    refused(evaluate("x", [operand]), "failed", reason)


def test_duplicate_operand_names_refuse():
    refused(evaluate("x", [num("x", 1), num("x", 2)]), "failed", "duplicate_operand")


def test_too_many_operands_refuse():
    many = [num(f"v{i}", i) for i in range(33)]
    refused(evaluate("v0", many), "failed", "too_many_operands")


def test_operands_must_be_a_list_of_objects():
    refused(evaluate("x", {"x": 1}), "failed", "wrong_type")
    refused(evaluate("x", ["x"]), "failed", "wrong_type")


# --- schema enforcement when called through the operation ---------------------------------

def _invoke(args):
    (op,) = calculator_operations()
    return op.invoke(args)


def test_invoke_rejects_schema_violations_as_typed_failures():
    assert _invoke({"expression": "1", "operands": [], "extra": 1}).reason == \
        "unknown_property"
    assert _invoke({"expression": "1"}).reason == "missing_required"
    assert _invoke({"expression": 1, "operands": []}).reason == "wrong_type"
    bad_kind = {"name": "x", "kind": "text", "value": "a", "unit": "", "source": "e"}
    assert _invoke({"expression": "x", "operands": [bad_kind]}).reason == "not_in_enum"
    missing_source = {"name": "x", "kind": "number", "value": 1, "unit": ""}
    assert _invoke({"expression": "x", "operands": [missing_source]}).reason == \
        "missing_required"


def test_invoke_matches_evaluate_on_valid_input():
    args = {"expression": "price * qty", "operands": OPS}
    assert _invoke(args).value == evaluate("price * qty", OPS).value


# --- executor integration -----------------------------------------------------------------

def test_runs_through_the_graph_executor_and_records_evidence():
    store = EvidenceStore()
    executor = Executor(Catalogue(calculator_operations()), store)
    node = TaskNode(id="n1", operation="M1_calculate",
                    arguments={"expression": "price * qty", "operands": OPS})
    (obs,) = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=(node,)))
    assert obs.status == "done"
    assert obs.value == {"kind": "number", "value": 10, "exact": "10", "unit": "USD"}
    assert len(obs.evidence_ids) == 1
    assert store.get(obs.evidence_ids[0])["kind"] == "number"


def test_executor_turns_refusals_into_observations():
    executor = Executor(Catalogue(calculator_operations()), EvidenceStore())
    node = TaskNode(id="n1", operation="M1_calculate",
                    arguments={"expression": "price + kg", "operands": OPS})
    (obs,) = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=(node,)))
    assert (obs.status, obs.reason) == ("failed", "mixed_units")


def test_organ_result_type_is_what_the_executor_expects():
    assert isinstance(evaluate("1", []), OrganResult)
