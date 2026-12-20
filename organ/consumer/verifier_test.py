#!/usr/bin/env python3
"""Gates for the symbolic verifier: argument validators and answer checks.

Pure Python on purpose: every case is a hand-built schema or evidence text,
so a failure names the rule (type, enum, date, unit, required, container,
grounding, arithmetic, count) rather than a tool-server round trip.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from organ.consumer import verifier as V  # noqa: E402


def schema(props, required=None):
    return {"type": "dict", "properties": props,
            "required": list(required or [])}


def rules(verdict):
    return [c.rule for c in verdict.checks if c.status == V.FAIL]


class ArgumentTypeTest(unittest.TestCase):
    def test_valid_record_accepts(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"},
                                       "city": {"type": "string"}}),
                               {"n": 3, "city": "Paris"})
        self.assertEqual(v.decision, V.ACCEPT)
        self.assertIsNone(v.repair)

    def test_numeric_string_is_repaired(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"}}), {"n": "5"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertEqual(v.repair, {"n": 5})
        self.assertIn("type", rules(v))

    def test_non_integral_number_is_not_repaired(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"}}), {"n": 5.5})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)

    def test_integral_float_is_repaired(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"}}), {"n": 5.0})
        self.assertEqual(v.repair, {"n": 5})

    def test_boolean_word_is_repaired(self):
        v = V.verify_arguments(schema({"b": {"type": "boolean"}}),
                               {"b": "false"})
        self.assertEqual(v.repair, {"b": False})

    def test_number_to_declared_string_is_repaired(self):
        v = V.verify_arguments(schema({"s": {"type": "string"}}), {"s": 7})
        self.assertEqual(v.repair, {"s": "7"})

    def test_union_type_accepts_any_member(self):
        v = V.verify_arguments(schema({"x": {"type": ["integer", "null"]}}),
                               {"x": None})
        self.assertEqual(v.decision, V.ACCEPT)

    def test_wrong_type_without_a_lossless_coercion_rejects(self):
        v = V.verify_arguments(schema({"s": {"type": "string"}}), {"s": ["a"]})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)


class ArgumentSchemaTest(unittest.TestCase):
    def test_missing_required_asks(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"}}, ["n"]), {})
        self.assertEqual(v.decision, V.ASK)
        self.assertIn("required", rules(v))

    def test_unknown_argument_is_rejected_and_dropped(self):
        v = V.verify_arguments(schema({"n": {"type": "integer"}}),
                               {"n": 1, "bogus": "x"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertEqual(v.repair, {"n": 1})

    def test_enum_exact_and_near_miss(self):
        s = schema({"m": {"type": "string", "enum": ["gini", "entropy"]}})
        self.assertEqual(V.verify_arguments(s, {"m": "gini"}).decision,
                         V.ACCEPT)
        v = V.verify_arguments(s, {"m": "Entropy"})
        self.assertEqual(v.repair, {"m": "entropy"})
        v = V.verify_arguments(s, {"m": "shannon"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)

    def test_enum_ambiguous_near_miss_is_not_repaired(self):
        s = schema({"m": {"type": "string", "enum": ["cat", "Cat"]}})
        v = V.verify_arguments(s, {"m": "CAT"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)

    def test_date_format_normalizes(self):
        s = schema({"d": {"type": "string", "format": "date"}})
        v = V.verify_arguments(s, {"d": "2023/04/10"})
        self.assertEqual(v.repair, {"d": "2023-04-10"})

    def test_date_hinted_by_name_is_checked_not_rewritten(self):
        # the source's own spelling may be the expected one: a hint only
        # validates, an explicit format normalizes
        s = schema({"birth_date": {"type": "string"}})
        v = V.verify_arguments(s, {"birth_date": "January 5, 1980"})
        self.assertEqual(v.decision, V.ACCEPT)
        self.assertIsNone(v.repair)
        v = V.verify_arguments(s, {"birth_date": "not a date"})
        self.assertEqual(v.decision, V.ASK)
        self.assertIsNone(v.repair)

    def test_unparseable_date_rejects(self):
        s = schema({"d": {"type": "string", "format": "date"}})
        v = V.verify_arguments(s, {"d": "sometime"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("format", rules(v))

    def test_unit_is_stripped_only_when_declared(self):
        s = schema({"dist": {"type": "number",
                             "description": "distance in km"}})
        v = V.verify_arguments(s, {"dist": "5 km"})
        self.assertEqual(v.repair, {"dist": 5})
        s2 = schema({"dist": {"type": "number", "description": "distance"}})
        v = V.verify_arguments(s2, {"dist": "5 km"})
        # an undeclared unit is not assumed away: the value stays a string
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)

    def test_bounds_and_pattern(self):
        s = schema({"n": {"type": "integer", "minimum": 1, "maximum": 10},
                    "code": {"type": "string", "pattern": "^[A-Z]{2}$"}})
        v = V.verify_arguments(s, {"n": 0, "code": "ab"})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("minimum", rules(v))
        self.assertIn("pattern", rules(v))

    def test_array_items_are_checked_and_repaired(self):
        s = schema({"xs": {"type": "array", "items": {"type": "integer"}}})
        v = V.verify_arguments(s, {"xs": ["1", 2]})
        self.assertEqual(v.repair, {"xs": [1, 2]})

    def test_scalar_for_array_is_wrapped(self):
        s = schema({"xs": {"type": "array", "items": {"type": "string"}}})
        v = V.verify_arguments(s, {"xs": "a"})
        self.assertEqual(v.repair, {"xs": ["a"]})

    def test_object_required_and_extra(self):
        s = schema({"o": {"type": "object",
                          "properties": {"a": {"type": "integer"}},
                          "required": ["a"],
                          "additionalProperties": False}})
        v = V.verify_arguments(s, {"o": {"b": 1}})
        self.assertEqual(v.decision, V.REJECT)  # absent required + extra key
        self.assertIn("required", rules(v))
        v = V.verify_arguments(s, {"o": {"a": 1, "b": 2}})
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("unknown", rules(v))

    def test_nested_array_of_objects(self):
        s = schema({"rows": {"type": "array", "items": {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"]}}})
        v = V.verify_arguments(s, {"rows": [{"n": "3"}]})
        self.assertEqual(v.repair, {"rows": [{"n": 3}]})

    def test_provenance_is_recorded_per_rule(self):
        v = V.verify_arguments(schema({"m": {"type": "string",
                                            "enum": ["a"]}}), {"m": "b"})
        self.assertEqual(v.checks[0].provenance, "schema")
        self.assertEqual(v.to_dict()["counts"][V.FAIL], 1)


class AnswerGroundingTest(unittest.TestCase):
    EV = ["I bought 3 apples and 2 pears at the market.",
          "The apples cost 5 dollars in total."]

    def test_stated_number_accepts(self):
        v = V.verify_answer("How many apples?", "3 apples", self.EV)
        self.assertEqual(v.decision, V.ACCEPT)

    def test_unstated_number_rejects(self):
        v = V.verify_answer("How many apples?", "11 apples", self.EV)
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("grounding", rules(v))

    def test_derived_number_accepts_with_arithmetic_provenance(self):
        v = V.verify_answer("What is the total?",
                            "5", ["I bought 3 apples and 2 pears."])
        self.assertEqual(v.decision, V.ACCEPT)
        self.assertTrue(any(c.provenance == "arithmetic" for c in v.checks))

    def test_string_answer_must_share_a_stem(self):
        v = V.verify_answer("Where did I buy them?", "at the market", self.EV)
        self.assertEqual(v.decision, V.ACCEPT)
        v = V.verify_answer("Where did I buy them?", "in Lisbon", self.EV)
        self.assertEqual(v.decision, V.REJECT)

    def test_polar_and_refusal_forms_accept(self):
        for a in ("yes", "no", "I don't know", "Not mentioned"):
            self.assertEqual(V.verify_answer("q?", a, self.EV).decision,
                             V.ACCEPT, a)

    def test_empty_answer_asks(self):
        self.assertEqual(V.verify_answer("q?", "", self.EV).decision, V.ASK)

    def test_no_evidence_asks(self):
        self.assertEqual(V.verify_answer("q?", "3", []).decision, V.ASK)


class AnswerArithmeticTest(unittest.TestCase):
    def test_difference_is_repaired_from_unique_pair(self):
        ev = ["The trip took 7 hours on the way out and 4 hours back."]
        v = V.verify_answer("How many more hours out than back?", "7", ev)
        self.assertEqual(v.decision, V.REJECT)
        self.assertEqual(v.repair, "3")

    def test_sum_is_checked_but_never_rewritten(self):
        # which numbers are operands is the extraction's job, so a sum is
        # reported as a mismatch without a deterministic repair
        ev = ["Two sessions: 40 minutes and 50 minutes."]
        v = V.verify_answer("What was the total time?", "15", ev)
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)

    def test_days_ago_is_repaired_from_question_date(self):
        ev = ["Session on 2023-04-01: I adopted the cat."]
        v = V.verify_answer("How many days ago did I adopt the cat?",
                            "5", ev, question_date="2023-04-10")
        self.assertEqual(v.decision, V.REJECT)
        self.assertEqual(v.repair, "9")

    def test_days_between_is_repaired(self):
        ev = ["Started 2023-01-01 and finished 2023-01-10."]
        v = V.verify_answer("How many days between start and finish?",
                            "8", ev, question_date="2023-02-01")
        self.assertEqual(v.repair, "9")

    def test_correct_arithmetic_accepts(self):
        ev = ["The trip took 7 hours on the way out and 4 hours back."]
        v = V.verify_answer("How many more hours out than back?", "3", ev)
        self.assertEqual(v.decision, V.ACCEPT)

    def test_ambiguous_candidates_reject_without_repair(self):
        ev = ["A 10, B 4, C 7."]
        v = V.verify_answer("What is the difference?", "99", ev)
        self.assertEqual(v.decision, V.REJECT)
        self.assertIsNone(v.repair)


class AnswerCountAndDateTest(unittest.TestCase):
    def test_count_against_a_stated_count_rejects(self):
        ev = ["I bought 3 apples."]
        v = V.verify_answer("How many apples did I buy?", "9", ev)
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("count", rules(v))
        self.assertIsNone(v.repair)

    def test_count_matching_a_stated_count_passes(self):
        ev = ["I bought 3 apples."]
        v = V.verify_answer("How many apples did I buy?", "3", ev)
        self.assertEqual(v.decision, V.ACCEPT)

    def test_count_without_a_stated_count_is_undecided(self):
        ev = ["I have a bike and 2 locks."]
        v = V.verify_answer("How many bikes do I have?", "2", ev)
        self.assertEqual(v.decision, V.ASK)

    def test_ungrounded_count_rejects_on_grounding(self):
        ev = ["I have a bike. I have a bike lock."]
        v = V.verify_answer("How many bikes do I have?", "1", ev)
        self.assertEqual(v.decision, V.REJECT)
        self.assertIn("grounding", rules(v))

    def test_date_answer_is_grounded(self):
        ev = ["We met on March 5, 2023 at the cafe."]
        v = V.verify_answer("When did we meet?", "March 5, 2023", ev)
        self.assertEqual(v.decision, V.ACCEPT)

    def test_unstated_date_rejects(self):
        ev = ["We met on March 5, 2023 at the cafe."]
        v = V.verify_answer("When did we meet?", "April 1, 2024", ev)
        self.assertEqual(v.decision, V.REJECT)

    def test_single_relevant_date_is_repaired_in_source_format(self):
        ev = ["We met on March 5, 2023 at the cafe."]
        v = V.verify_answer("When did we meet?", "2024-04-01", ev)
        self.assertEqual(v.repair, "March 5, 2023")

    def test_date_digits_are_not_counted_as_operands(self):
        ev = ["On 2023-04-01 the reading was 12."]
        v = V.verify_answer("What was the reading?", "12", ev)
        self.assertEqual(v.decision, V.ACCEPT)


class ConsumerWireTest(unittest.TestCase):
    """The consumer answer() hook: identity when off, repair/abstain when on."""

    KEYS = ("REBAR_STEP_CONTROLLER", "REBAR_STEP_CONTROLLER_MODE",
            "REBAR_STEP_CONTROLLER_ABSTAIN",
            "REBAR_STEP_CONTROLLER_REPAIR", "REBAR_VERIFIER")

    def setUp(self):
        try:
            from organ.consumer import consumer_extract as CE
        except Exception as exc:  # the verifier is pure; the wire test is not
            self.skipTest("consumer unavailable: %s" % exc)
        self.CE = CE
        self.saved = {k: os.environ.get(k) for k in self.KEYS}

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def ctx(self, text):
        return {"doc": text, "spans": [(0, len(text), "s")]}

    def wire(self, q, text, res):
        """The consumer's controller stage, without a tool handle."""
        return self.CE._controlled(q, None, self.ctx(text), res)

    def test_off_is_identity(self):
        for k in self.KEYS:
            os.environ.pop(k, None)
        res = ("answer", "99 apples", None)
        self.assertEqual(self.wire("How many apples?", "I bought 3 apples.",
                                   res), res)

    def test_on_repairs_a_difference_from_a_forced_operand_pair(self):
        os.environ["REBAR_STEP_CONTROLLER"] = "1"
        got = self.wire(
            "How many more hours did the outbound trip take than the return?",
            "The outbound trip took 7 hours and the return trip 4.",
            ("answer", "7", None))
        self.assertEqual(got[1], "3")

    def test_abstain_switch_turns_an_unverified_answer_into_a_refusal(self):
        os.environ["REBAR_STEP_CONTROLLER"] = "1"
        os.environ["REBAR_STEP_CONTROLLER_ABSTAIN"] = "1"
        got = self.wire("Where did I buy them?",
                        "I bought apples at the market.",
                        ("answer", "Lisbon", None))
        self.assertEqual(got[0], "abstain")

    def test_repair_switch_off_keeps_the_answer(self):
        os.environ["REBAR_STEP_CONTROLLER"] = "1"
        os.environ["REBAR_STEP_CONTROLLER_REPAIR"] = "0"
        got = self.wire(
            "How many more hours did the outbound trip take than the return?",
            "The outbound trip took 7 hours and the return trip 4.",
            ("answer", "7", None))
        self.assertEqual(got[1], "7")


class GateTest(unittest.TestCase):
    def test_default_is_off_and_switch_is_opt_in(self):
        saved = os.environ.pop("REBAR_VERIFIER", None)
        try:
            self.assertFalse(V.enabled())
            os.environ["REBAR_VERIFIER"] = "1"
            self.assertTrue(V.enabled())
            os.environ["REBAR_VERIFIER_ANSWER"] = "0"
            self.assertFalse(V.enabled("answer"))
            self.assertTrue(V.enabled("args"))
        finally:
            for k in ("REBAR_VERIFIER", "REBAR_VERIFIER_ANSWER"):
                os.environ.pop(k, None)
            if saved is not None:
                os.environ["REBAR_VERIFIER"] = saved


if __name__ == "__main__":
    unittest.main(verbosity=2)
