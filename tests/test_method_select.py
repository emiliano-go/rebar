"""Unit tests for the supervised method selector organ."""
import unittest
from pathlib import Path
import tempfile

import numpy as np

from organ.method_select import (
    FEATURE_NAMES,
    MethodSelector,
    _BM25,
    _contains_phrase,
    _method_fields,
    auxiliary_role,
)


def fn(name, description="", properties=None, required=None):
    params = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required
    return {"name": name, "description": description, "parameters": params}


CATALOGUE = {
    "fs.cat": fn("fs.cat", "Display the contents of a file from the current "
                 "directory.", {"file_name": {"type": "string",
                                              "description": "file to show"}}),
    "fs.cd": fn("fs.cd", "Change the current working directory to a folder.",
                {"folder": {"type": "string",
                            "description": "folder to change to"}}),
    "math.add": fn("math.add", "Add two integers and return the sum.",
                   {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   required=["a", "b"]),
    "weather.now": fn("weather.now", "Current weather for a city.",
                      {"city": {"type": "string"}}),
}


class MethodSelectorTest(unittest.TestCase):
    def test_feature_matrix_shape(self):
        sel = MethodSelector()
        names, X = sel.feature_matrix("show the file", CATALOGUE)
        self.assertEqual(names, list(CATALOGUE))
        self.assertEqual(X.shape, (len(CATALOGUE), len(FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_untrained_prefers_matching_method(self):
        sel = MethodSelector()
        # the CQ head has no backend here, so lexical evidence decides
        ranked = sel.rank("change the directory to /tmp", CATALOGUE)
        self.assertEqual(ranked[0][0], "fs.cd")
        ranked = sel.rank("what is the weather in Paris", CATALOGUE)
        self.assertEqual(ranked[0][0], "weather.now")

    def test_rank_is_total_and_deterministic(self):
        sel = MethodSelector()
        first = sel.rank("zzz qqq", CATALOGUE)
        self.assertEqual(len(first), len(CATALOGUE))
        self.assertEqual(first, sel.rank("zzz qqq", CATALOGUE))

    def test_trained_weights_change_the_order(self):
        sel = MethodSelector()
        query = "file a and b"
        names, X = sel.feature_matrix(query, CATALOGUE)
        col = FEATURE_NAMES.index("req_cov")
        # the query states both required parameters of math.add and none of
        # fs.cat's (it has none): the feature has to say so
        self.assertGreater(X[names.index("math.add"), col],
                           X[names.index("fs.cat"), col])
        w = np.zeros(len(FEATURE_NAMES))
        w[col] = 1.0
        sel.w, sel.b = w, 0.0
        ranked = sel.rank(query, CATALOGUE)
        self.assertEqual(ranked[0][0], "math.add")

    def test_save_and_load_round_trip(self):
        sel = MethodSelector(w=np.arange(len(FEATURE_NAMES), dtype=float),
                             b=0.5, mean=np.zeros(len(FEATURE_NAMES)),
                             std=np.ones(len(FEATURE_NAMES)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.npz"
            sel.save(path)
            got = MethodSelector.from_weights(path)
        self.assertIsNotNone(got.w)
        np.testing.assert_allclose(got.w, sel.w)
        self.assertAlmostEqual(got.b, 0.5)

    def test_missing_weights_files_are_not_fatal(self):
        got = MethodSelector.from_weights(Path("/nonexistent/weights.npz"))
        self.assertIsNone(got.w)

    def test_bm25_prefers_the_matching_document(self):
        bm = _BM25({"file": ["file", "contents"], "weather": ["weather", "city"]})
        scores = bm.scores(["weather", "city"])
        self.assertGreater(scores["weather"], scores["file"])

    def test_phrase_needs_contiguity(self):
        self.assertTrue(_contains_phrase(["show", "the", "file"], ["file"]))
        self.assertFalse(_contains_phrase(["show", "the", "file"],
                                         ["file", "show"]))

    def test_auxiliary_observation_demoted_without_observation_cue(self):
        from organ.method_select import auxiliary_role as role
        self.assertEqual(role(fn("displayCarStatus", "show car state")),
                         "observation")
        self.assertEqual(role(fn("check_tire_pressure", "check tires")),
                         "observation")
        self.assertEqual(role(fn("get_current_time", "current time")),
                         "observation")
        self.assertEqual(role(fn("get_symbol_by_name", "resolve a symbol")),
                         "provider")
        self.assertEqual(role(fn("get_weather", "weather forecast")), "")
        sel = MethodSelector()
        catalogue = {
            "displayCarStatus": fn("displayCarStatus", "show car status"),
            "fillFuelTank": fn("fillFuelTank", "fill the tank with fuel"),
        }
        wide = sel.rank("car", catalogue)
        gated = sel.rank("car", catalogue, demote_auxiliary=True)
        self.assertEqual(wide[0][0], "displayCarStatus")
        self.assertEqual(gated[0][0], "fillFuelTank")
        # the observation stays near the front for shortlists, not dropped
        self.assertEqual({name for name, _score in gated[:2]},
                         {"fillFuelTank", "displayCarStatus"})
        cued = sel.rank("display the car status", catalogue,
                        demote_auxiliary=True)
        self.assertEqual(cued[0][0], "displayCarStatus")

    def test_held_out_function_not_a_candidate_before_release(self):
        from tool_system.method_select_eval import held_out_names
        entry = {"missed_function": {"1": ["sort"], "3": ["find"]}}
        self.assertEqual(held_out_names(entry, 0), {"sort", "find"})
        self.assertEqual(held_out_names(entry, 1), {"find"})
        self.assertEqual(held_out_names(entry, 3), set())

    def test_method_fields_split_camel_case(self):
        fields = _method_fields(fn("getWeather", "weather",
                                   {"cityName": {"type": "string",
                                                 "description": "city"}}))
        self.assertIn("weather", fields["name"])
        self.assertIn("city", fields["params"])


if __name__ == "__main__":
    unittest.main()
