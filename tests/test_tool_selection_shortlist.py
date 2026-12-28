"""Systematic patterns for query -> function selection.

These tests exercise the lexical schema surface, the neural/lexical hybrid
and the confidence gate without a model backend: multilingual folding,
morphological evidence, duplicate identifiers, ambiguous enum values, weak
stopword-only matches and adaptive shortlist depth.
"""
import os
import unittest
from unittest import mock

from core_py import schema_surface as S
from tool_system import bfcl_shortlist as B


def fn(name, description="", properties=None, required=None):
    params = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required
    return {"name": name, "description": description, "parameters": params}


class FakeHead:
    def __init__(self, ranking, neural=True):
        self.ranking = list(ranking)
        self.neural = neural

    def rank(self, query, specs):
        return [(n, s) for n, s in self.ranking if n in specs]

    def rank_info(self, query, specs):
        return self.rank(query, specs), self.neural


class CanonicalEvidenceTest(unittest.TestCase):
    def test_morphological_variants_do_not_double_count(self):
        # The same word in two inflections is one piece of evidence, not two.
        self.assertEqual(S._canonical_tokens("accelerates"),
                         S._canonical_tokens("acceleration"))
        specs = [
            fn("kinematics.calculate_distance",
               "Calculate distance from initial speed, acceleration and time "
               "interval for motion along a straight line.",
               {"initial_speed": {"type": "integer"},
                "acceleration": {"type": "integer"},
                "time": {"type": "integer"}}),
            fn("kinematics.calculate_final_speed",
               "Calculate the final speed of an object that starts from an "
               "initial speed and then accelerates for a certain duration.",
               {"initial_speed": {"type": "float"},
                "acceleration": {"type": "float"},
                "time": {"type": "float"}}),
        ]
        query = ("Calculate the distance of a car moving at an initial speed "
                 "of 20 m/s and then accelerates at 10 m/s^2 for 5 seconds?")
        got = S.bounded_shortlist(query, specs, k=2)
        self.assertEqual(got["candidates"][0], "kinematics.calculate_distance")

    def test_diacritics_fold_for_latin_scripts(self):
        specs = [
            fn("ride.ride", "Tìm chuyến đi phù hợp cho khách hàng."),
            fn("ride.weather", "Tìm thời tiết ở địa điểm."),
        ]
        got = S.bounded_shortlist(
            "Tôi cần một chuyến xe loại Plus trong 10 phút.", specs, k=2)
        self.assertEqual(got["candidates"][0], "ride.ride")

        specs = [fn("configuracion", "Cambiar la configuración del sistema"),
                 fn("impresora", "Imprimir un documento")]
        got = S.bounded_shortlist("cambiar configuracion", specs, k=2)
        self.assertEqual(got["candidates"][0], "configuracion")

    def test_cjk_bigrams_match_schema_text(self):
        specs = [
            fn("news.search", "搜索最新新闻和体育资讯"),
            fn("weather.get", "查询城市天气"),
        ]
        got = S.bounded_shortlist("搜索最近的新闻", specs, k=2)
        self.assertEqual(got["candidates"][0], "news.search")
        toks = S._canonical_tokens("搜索新闻")
        self.assertIn("搜索", toks)
        self.assertIn("新闻", toks)

    def test_stopword_only_match_is_marked_weak(self):
        specs = [
            fn("alpha_tool", "change settings",
               {"value": {"type": "string", "description": "is used"}}),
            fn("beta_tool", "change settings",
               {"value": {"type": "string", "description": "is used"}}),
        ]
        got = S.bounded_shortlist("what is zzz", specs, k=2)
        self.assertTrue(got["weak"])
        got = S.bounded_shortlist("alpha settings", specs, k=2)
        self.assertFalse(got["weak"])
        self.assertEqual(got["candidates"][0], "alpha_tool")

    def test_ambiguous_enum_value_does_not_outvote_sibling_prose(self):
        specs = [
            fn("start_session", "Initiate an on-call support session.",
               {"kind": {"type": "string", "enum": ["mbox"]}}),
            fn("create_workspace",
               "Create a new workspace in the mbox system based on a git "
               "branch.", {"name": {"type": "string"}}),
        ]
        got = S.bounded_shortlist(
            "create a workspace in the mbox system from git", specs, k=2)
        self.assertEqual(got["candidates"][0], "create_workspace")

    def test_duplicate_sanitized_names_keep_aligned_scores(self):
        specs = [
            fn("same_tool", "alpha beta"),
            fn("same_tool", "gamma delta"),
        ]
        got = S.bounded_shortlist("gamma delta", specs, k=2)
        self.assertEqual(len(got["score_list"]), 2)
        self.assertGreater(got["score_list"][1], got["score_list"][0])



    def test_ies_plural_keeps_both_readings(self):
        self.assertIn("movi", S._canonical_tokens("movies"))
        self.assertIn("movy", S._canonical_tokens("movies"))
        specs = [
            fn("movie.search", "find movies playing nearby"),
            fn("weather.get", "current weather forecast"),
        ]
        got = S.bounded_shortlist("movie showtimes tonight", specs, k=2)
        self.assertEqual(got["candidates"][0], "movie.search")

    def test_open_domain_date_examples_are_not_prose_evidence(self):
        self.assertEqual(S._prose_tokens("2023-04-15"), [])
        self.assertNotIn("2023", S._prose_tokens("on 2023-04-15 at 10:30"))
        specs = [
            fn("weather.get", "Retrieve the forecast for a city.",
               {"date": {"type": "string",
                         "description": "e.g. '2023-04-15'"}}),
            fn("home.schedule", "Schedule a property visit.",
               {"visit_date": {"type": "string",
                               "description": "format 'YYYY-MM-DD', e.g. "
                                              "'2023-04-15'"}}),
        ]
        got = S.bounded_shortlist(
            "forecast for Lagunitas on 2023-04-15", specs, k=2)
        self.assertEqual(got["candidates"][0], "weather.get")
        # the same number in a tool NAME still identifies it
        named = [fn("route_66", "drive route"), fn("route_99", "drive route")]
        got = S.bounded_shortlist("route 66", named, k=2)
        self.assertEqual(got["candidates"][0], "route_66")

    def test_retrieval_intent_verb_expands_to_search_family(self):
        specs = [
            fn("search_notes", "Returns saved notes and documents."),
            fn("random_notes", "Provides guidance in response to a question."),
        ]
        got = S.bounded_shortlist(
            "I am looking for guidance about a project", specs, k=2)
        self.assertEqual(got["candidates"][0], "search_notes")

    def test_wh_question_without_evidence_uses_knowledge_prior(self):
        specs = [
            fn("weather.current",
               "Fetches current weather information for a location."),
            fn("knowledge.search",
               "Search the web for up-to-date information and answers to "
               "questions."),
        ]
        got = S.bounded_shortlist("what is the Imjin war", specs, k=2)
        self.assertEqual(got["candidates"][0], "knowledge.search")
        self.assertFalse(got["weak"])
        # an ordinary request keeps its own words and still picks weather
        got = S.bounded_shortlist("weather in Paris tomorrow", specs, k=2)
        self.assertEqual(got["candidates"][0], "weather.current")


    def test_long_names_do_not_lose_cover_bonus_after_five_words(self):
        name = "get_alpha_detail_experience_and_education"
        spec = fn(name, "x")
        _fields, covers, _phrases, _q = S._shortlist_arrays(
            [(name, spec)], "alpha detail")
        self.assertEqual(len(covers[0]), 5)

    def test_knowledge_prior_is_opt_out_for_relevance(self):
        specs = [
            fn("qa.search", "Search the web for up-to-date information."),
            fn("cookbook.search", "Search cooking recipes by keyword."),
        ]
        query = "What is happening in China right now?"
        with_prior = S.bounded_shortlist(query, specs, k=2)
        self.assertEqual(with_prior["candidates"][0], "qa.search")
        without = S.bounded_shortlist(query, specs, k=2,
                                      knowledge_prior=False)
        self.assertNotIn("qa.search", without["candidates"])

    def test_phrase_bonus_survives_stopwords_in_tool_names(self):
        specs = [
            fn("search_for_notes", "notes"),
            fn("notes", "notes"),
        ]
        got = S.bounded_shortlist("search for notes", specs, k=2)
        self.assertEqual(got["candidates"][0], "search_for_notes")

        specs = [
            fn("search_for_notes", "notes"),
            fn("search_more_notes", "notes"),
        ]
        got = S.bounded_shortlist("search for notes", specs, k=2)
        self.assertEqual(got["candidates"][0], "search_for_notes")
        self.assertEqual(got["decision"], "ok")

    def test_other_language_stopwords_do_not_hide_english_evidence(self):
        specs = [
            fn("war_atlas", "battles and campaigns"),
            fn("weather_forecast", "maps and weather forecast"),
        ]
        got = S.bounded_shortlist("what is the war map", specs, k=2)
        self.assertEqual(got["candidates"][0], "war_atlas")
        for word in ("war", "die", "den", "son"):
            self.assertIn(word, S._canonical_tokens(f"what is the {word} map"))

class HybridShortlistTest(unittest.TestCase):
    def setUp(self):
        B._reset_neural_shortlist_stats()

    def _with_head(self, head, fn):
        with mock.patch("organ.function_call_head.get_function_call_head",
                        return_value=head):
            return fn()

    def test_duplicate_canonical_names_both_survive_hybrid(self):
        specs = {
            "a.same": {"name": "same_tool", "description": "alpha beta"},
            "b.same": {"name": "same_tool", "description": "gamma delta"},
        }
        head = FakeHead([("a.same", 0.5), ("b.same", 0.5)])
        with mock.patch.dict(os.environ, {"BFCL_SHORTLIST_DOMINANCE": "0"}):
            keep = self._with_head(head, lambda: B._neural_tool_shortlist(
                "gamma delta", specs, "multiple"))
        self.assertEqual(set(keep), {"a.same", "b.same"})
        self.assertEqual(keep[0], "b.same")

    def test_weak_stopword_lexical_does_not_outvote_neural(self):
        specs = {
            "a": {"name": "alpha_tool", "description": "alpha beta"},
            "b": {"name": "beta_tool", "description": "is to"},
        }
        head = FakeHead([("a", 0.9), ("b", 0.5)])
        keep = self._with_head(head, lambda: B._neural_tool_shortlist(
            "what is to", specs, "multiple"))
        self.assertEqual(keep[0], "a")

    def test_retrieval_request_keeps_action_leader_unpruned(self):
        specs = {
            "hotel.reserve": {"name": "reserve_hotel",
                              "description": "reserve a hotel room for a stay"},
            "hotel.search": {"name": "search_hotel",
                             "description": "search for hotels in a city"},
        }
        head = FakeHead([("hotel.reserve", 0.9), ("hotel.search", 0.1)])
        with mock.patch.dict(os.environ, {"BFCL_SHORTLIST_DOMINANCE": "1"}):
            keep = self._with_head(head, lambda: B._neural_tool_shortlist(
                "Find me a hotel to reserve", specs, "multiple"))
        self.assertIn("hotel.search", keep)

    def test_toolset_gate_extends_only_above_every_kept_tool(self):
        from tool_system import bfcl_toolset as TS

        class FakeSelector:
            def intern_spec(self, entry):
                return {"a": 1, "b": 2, "c": 3}[entry["name"]]

            def rank(self, query, menu, k=4, beam=8):
                # selector's own order would put b ahead of a on a tie
                return [(2, 5.0), (1, 5.0), (3, 4.0)]

        specs = {
            "a": {"name": "a", "description": "a"},
            "b": {"name": "b", "description": "b"},
            "c": {"name": "c", "description": "c"},
        }
        TS._reset_stats()
        with mock.patch.object(TS, "_selector", return_value=FakeSelector()):
            got = TS._toolset_shortlist("q", specs, "multiple",
                                        ["a", "b"])
        # tie keeps the neural order, and c=4.0 is below the ceiling a=5.0
        self.assertEqual(got, ["a", "b"])

    def test_dominant_single_tool_answer_is_pruned(self):
        specs = {
            "a": {"name": "get_weather",
                  "description": "weather forecast for a city"},
            "b": {"name": "find_flight",
                  "description": "flight search and booking"},
        }
        head = FakeHead([("a", 0.5), ("b", 0.45), ])
        with mock.patch.dict(os.environ, {"BFCL_SHORTLIST_DOMINANCE": "1"}):
            keep = self._with_head(head, lambda: B._neural_tool_shortlist(
                "weather forecast tomorrow", specs, "multiple"))
        self.assertEqual(keep, ["a"])
        with mock.patch.dict(os.environ, {"BFCL_SHORTLIST_DOMINANCE": "0"}):
            keep = self._with_head(head, lambda: B._neural_tool_shortlist(
                "weather forecast tomorrow", specs, "multiple"))
        self.assertEqual(keep[0], "a")
        self.assertIn("b", keep)
        with mock.patch.dict(os.environ, {"BFCL_SHORTLIST_DOMINANCE": "1"}):
            keep = self._with_head(head, lambda: B._neural_tool_shortlist(
                "weather forecast tomorrow", specs, "parallel"))
        self.assertIn("b", keep)


if __name__ == "__main__":
    unittest.main()
