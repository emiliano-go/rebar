"""Tests for the Structured Data Organ and the Verification & Calibration Organ."""
from __future__ import annotations

import unittest

from organ.structured_data import (
    Abstention, aggregate_table, answer_structured_question, cell_types,
    infer_table_schema, parse_table,
)
from organ.verification import (
    VERDICT_ABSTAIN, VERDICT_FAIL, VERDICT_PASS, VERDICT_UNKNOWN,
    calibrate_confidence, calibration_report, evidence_sufficiency,
    nli_score, verify_answer,
)


SALES_CSV = (
    "region,product,revenue,units,date\n"
    "East,Widget,1200,30,2024-01-15\n"
    "West,Gadget,800,20,2024-01-16\n"
    "East,Gadget,400,10,2024-01-17\n"
    "West,Widget,900,25,2024-01-18\n"
)


class TestSchemaInference(unittest.TestCase):
    def test_csv_schema_types_and_units(self):
        schema = infer_table_schema(SALES_CSV)
        self.assertEqual(schema["source"], "csv")
        self.assertEqual(schema["n_rows"], 4)
        self.assertEqual(schema["schema"]["region"]["type"], "string")
        self.assertEqual(schema["schema"]["revenue"]["type"], "number")
        self.assertEqual(schema["schema"]["units"]["type"], "number")
        self.assertEqual(schema["schema"]["date"]["type"], "date")

    def test_list_of_dicts_schema(self):
        rows = [
            {"name": "a", "score": 10},
            {"name": "b", "score": 20},
        ]
        types = cell_types(rows)
        self.assertEqual(types["name"], "string")
        self.assertEqual(types["score"], "number")

    def test_list_of_lists_schema(self):
        table = [["city", "pop"], ["A", 100], ["B", 200]]
        types = cell_types(table)
        self.assertEqual(types["pop"], "number")

    def test_parallel_list_dict(self):
        data = {"x": [1, 2, 3], "y": ["a", "b", "c"]}
        types = cell_types(data)
        self.assertEqual(types["x"], "number")
        self.assertEqual(types["y"], "string")

    def test_json_string(self):
        import json
        data = json.dumps([{"a": 1}, {"a": 2}])
        types = cell_types(data)
        self.assertEqual(types["a"], "number")

    def test_percent_and_currency_typing(self):
        rows = [
            {"margin": "12%", "price": "$9.99"},
            {"margin": "5%", "price": "$4.50"},
        ]
        types = cell_types(rows)
        self.assertEqual(types["margin"], "percent")
        self.assertEqual(types["price"], "currency")

    def test_unit_detection(self):
        rows = [{"dist": "10 km"}, {"dist": "20 km"}]
        schema = infer_table_schema(rows)
        self.assertEqual(schema["schema"]["dist"]["unit"], "km")


class TestFiltersAndAggregates(unittest.TestCase):
    def test_sum(self):
        self.assertEqual(aggregate_table(SALES_CSV, "revenue", "sum"), 3300)

    def test_count(self):
        self.assertEqual(aggregate_table(SALES_CSV, "revenue", "count"), 4)

    def test_avg_min_max(self):
        self.assertEqual(aggregate_table(SALES_CSV, "revenue", "avg"), 825)
        self.assertEqual(aggregate_table(SALES_CSV, "revenue", "min"), 400)
        self.assertEqual(aggregate_table(SALES_CSV, "revenue", "max"), 1200)

    def test_filter_equality(self):
        out = aggregate_table(SALES_CSV, "revenue", "sum",
                              filters=[("region", "East", "==")])
        self.assertEqual(out, 1600)

    def test_filter_comparison(self):
        out = aggregate_table(SALES_CSV, "units", "sum",
                              filters=[("units", "20", ">")])
        self.assertEqual(out, 55)  # 30 + 25

    def test_group_by(self):
        out = aggregate_table(SALES_CSV, "revenue", "sum", group_by="region")
        self.assertEqual(out, {"East": 1600, "West": 1700})


class TestAbstention(unittest.TestCase):
    def test_unknown_column_abstains(self):
        with self.assertRaises(Abstention):
            aggregate_table(SALES_CSV, "nope", "sum")

    def test_unknown_column_in_question_abstains(self):
        result = answer_structured_question(SALES_CSV,
                                            "what is the total of the missing column?")
        self.assertTrue(result.abeyance)
        self.assertIn("abstain", str(result.answer))

    def test_non_numeric_column_under_sum_abstains(self):
        with self.assertRaises(Abstention):
            aggregate_table(SALES_CSV, "region", "sum")

    def test_empty_filter_abstains(self):
        result = answer_structured_question(
            SALES_CSV, "total revenue where region = Narnia")
        self.assertTrue(result.abeyance)
        self.assertIn("no matching rows", str(result.answer))


class TestAnswerStructuredQuestion(unittest.TestCase):
    def test_sum_question(self):
        result = answer_structured_question(SALES_CSV, "what is the total revenue?")
        self.assertFalse(result.abeyance)
        self.assertEqual(result.answer, 3300)
        self.assertEqual(result.operation, "sum")
        self.assertEqual(result.column, "revenue")
        self.assertEqual(result.matched_rows, 4)
        self.assertEqual(sorted(result.grounded_rows), [0, 1, 2, 3])

    def test_count_question(self):
        result = answer_structured_question(SALES_CSV, "how many units are there?")
        self.assertEqual(result.answer, 4)

    def test_grounded_rows_subset(self):
        result = answer_structured_question(
            SALES_CSV, "total revenue where region = East")
        self.assertEqual(result.answer, 1600)
        self.assertEqual(sorted(result.grounded_rows), [0, 2])


class TestVerifyAnswer(unittest.TestCase):
    def test_pass(self):
        report = verify_answer(
            "What year was the Eiffel Tower completed?",
            "1889",
            ["The Eiffel Tower was completed in 1889."],
        )
        self.assertIn(report.verdict, (VERDICT_PASS, VERDICT_UNKNOWN))

    def test_fail_contradiction(self):
        report = verify_answer(
            "What year was the Eiffel Tower completed?",
            "1900",
            ["The Eiffel Tower was completed in 1889."],
        )
        self.assertEqual(report.verdict, VERDICT_FAIL)

    def test_unknown_no_number_in_evidence(self):
        report = verify_answer(
            "How many people attended?",
            "42",
            ["The event was held in the town hall."],
        )
        self.assertIn(report.verdict, (VERDICT_UNKNOWN, VERDICT_ABSTAIN))

    def test_type_mismatch_abstains(self):
        report = verify_answer("How many?", "the town hall",
                               ["the town hall"])
        self.assertEqual(report.verdict, VERDICT_ABSTAIN)

    def test_no_evidence_abstains(self):
        report = verify_answer("What is X?", "Y", [])
        self.assertEqual(report.verdict, VERDICT_ABSTAIN)


class TestEvidenceSufficiency(unittest.TestCase):
    def test_sufficient(self):
        report = evidence_sufficiency(
            "How many people attended?",
            ["120 people attended the meeting."],
        )
        self.assertTrue(report.sufficient)

    def test_insufficient_number_missing(self):
        report = evidence_sufficiency(
            "How many people attended?",
            ["The meeting was well attended."],
        )
        self.assertFalse(report.sufficient)

    def test_insufficient_no_evidence(self):
        report = evidence_sufficiency("How many?", [])
        self.assertFalse(report.sufficient)
        self.assertEqual(report.reason, "no_evidence")


class TestCalibration(unittest.TestCase):
    def test_confidence_bounds(self):
        for args in [(1.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.5, 0.2, 0.5)]:
            conf = calibrate_confidence(*args)
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)

    def test_confidence_monotonic_in_entailment(self):
        low = calibrate_confidence(0.2, 0.0, 0.5)
        high = calibrate_confidence(0.9, 0.0, 0.5)
        self.assertLessEqual(low, high)

    def test_contradiction_lowers_confidence(self):
        base = calibrate_confidence(0.5, 0.0, 0.5)
        contrad = calibrate_confidence(0.5, 0.8, 0.5)
        self.assertLess(contrad, base)

    def test_calibration_report(self):
        pairs = [(0.9, True), (0.9, True), (0.9, False)]
        report = calibration_report(pairs)
        self.assertEqual(report["n"], 3)
        self.assertAlmostEqual(report["accuracy"], 2 / 3, places=3)
        self.assertGreaterEqual(report["ece"], 0.0)

    def test_nli_score_entailment(self):
        score = nli_score("The cat is on the mat.", "The cat is on the mat.")
        self.assertGreater(score["entailment"], score["contradiction"])


if __name__ == "__main__":
    unittest.main()
