import unittest

from organ.dialogue_state import DialogueState
from organ.mt_turn_retrieval import (
    enabled, rank_history, select_previous, select_rows)


class TurnRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.state = DialogueState()
        self.state.record_call(
            "get_weather", {"city": "Paris"},
            '{"temp": 21, "condition": "sunny"}')
        self.state.record_call(
            "send_email", {"to": "bob@example.com"},
            "queued message 7")
        self.state.record_call(
            "set_alarm", {"time": "07:00"}, "alarm 3 armed")

    def test_tool_history_keeps_bounded_result(self):
        self.assertTrue(self.state.tool_history)
        for row in self.state.tool_history:
            self.assertIn("result", row)
            self.assertLessEqual(len(row["result"]), 400)

    def test_relevance_replaces_second_newest_only(self):
        rows = select_rows("what was the weather in Paris?", self.state)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["name"], "get_weather")
        self.assertEqual(rows[1]["name"], "set_alarm")
        text = select_previous("what was the weather in Paris?", self.state)
        self.assertEqual(len(text), 2)
        self.assertIn("sunny", text[0])
        self.assertIn("alarm 3 armed", text[1])

    def test_no_overlap_keeps_latest_two(self):
        rows = select_rows("qqq zzz", self.state)
        self.assertEqual([r["name"] for r in rows],
                         ["send_email", "set_alarm"])

    def test_rank_prefers_matching_document(self):
        history = list(self.state.tool_history)
        scored = rank_history("send email bob", history)
        self.assertEqual(scored[0][1], 1)

    def test_env_switch(self):
        self.assertFalse(enabled({"REBAR_MT_TURN_RETRIEVAL": "0"}))
        self.assertTrue(enabled({"REBAR_MT_TURN_RETRIEVAL": "1"}))


if __name__ == "__main__":
    unittest.main()
