import unittest

from organ.dialogue_state import DialogueState
from organ.mt_state_contract import CONTRACT_VERSION, validate_state_dict


class DialogueStateTests(unittest.TestCase):
    def test_records_provenance_and_resolves_ordinals(self):
        state = DialogueState()
        state.observe_user("list files")
        state.record_call("find", {"path": "."},
                          {"matches": ["a.txt", "b.txt", "c.txt"]})
        state.observe_user("place an order")
        state.record_call("place_order", {"symbol": "XYZ"},
                          {"order_id": 88, "status": "filled"})

        self.assertEqual(state.latest("file").value, "c.txt")
        self.assertEqual(state.ordinal("file", "first").value, "a.txt")
        self.assertEqual(state.ordinal("file", "second").value, "b.txt")
        self.assertEqual(state.resolve("order_id", "last").value, 88)
        self.assertIn("order_id=88", state.summary())
        self.assertEqual(state.values("file")[0].producer, "find")

    def test_records_ids_from_nested_results_and_roundtrips(self):
        state = DialogueState()
        state.observe_user("book it")
        state.record_call("book_flight", {"travel_from": "AAA"},
                          '{"booking": {"booking_id": "BK-7"}, "cost": 120}')
        self.assertEqual(state.latest("booking_id").value, "BK-7")

        state.add_pending("book a flight", missing=("travel_date",),
                          method="book_flight")
        restored = DialogueState.from_dict(state.to_dict())
        self.assertEqual(restored.latest("booking_id").value, "BK-7")
        self.assertEqual(restored.pending[0].missing, ("travel_date",))
        self.assertIn("missing=travel_date", restored.summary())

    def test_pending_clears_and_errors_are_visible(self):
        state = DialogueState()
        state.observe_user("delete it")
        state.record_call("rm", {"file_name": "x.txt"},
                          "Error: file not found")
        state.add_pending("delete it", method="rm")
        self.assertIn("not found", state.tool_errors[-1].lower())
        self.assertIn("pending:", state.summary())
        state.clear_pending()
        self.assertFalse(state.pending)

    def test_goal_revision_archival_and_plan_cursor(self):
        state = DialogueState()
        state.observe_user("book a flight")
        state.set_goal("book a flight", method="book_flight",
                       required=("date", "city"),
                       slots={"date": "2026-01-01"})
        state.set_plan_cursor([
            {"name": "book_flight", "args": {"date": "2026-01-01"}},
            {"name": "verify", "args": {}},
        ])
        self.assertEqual(len(state.plan_cursor), 2)
        state.update_slot("date", "2026-02-01",
                          source="user revision")
        self.assertEqual(state.revision_count, 1)
        self.assertEqual(state.plan_cursor, [])
        self.assertEqual(state.goal.slot_sources["date"], "user revision")
        self.assertIn("revision_count=1", state.summary())
        self.assertIn("goal=book a flight", state.summary())

        state.set_goal("send the itinerary", method="send_message")
        self.assertEqual(len(state.archived_goals), 1)
        self.assertEqual(state.archived_goals[0].status, "archived")
        self.assertEqual(state.goal.method, "send_message")
        state.observe_availability(["book_flight"], offered=False)
        self.assertEqual(state.availability["book_flight"], "missing")
        state.record_clarify("Which date?")
        self.assertIn("clarify_count=1", state.summary())
        self.assertFalse(state.clarify_budget_exhausted())
        state.record_clarify("Which date?")
        self.assertTrue(state.clarify_budget_exhausted())

    def test_contract_version_and_long_summary_bounds(self):
        state = DialogueState()
        state.observe_user("go")
        state.set_goal("do a long task", required=("slot",))
        for i in range(20):
            state.record_call("read_file", {"file_name": "f%d" % i},
                              {"file_name": "f%d" % i})
        state.add_pending("need a value", missing=("value",))
        raw = state.to_dict()
        self.assertEqual(raw["contract_version"], CONTRACT_VERSION)
        self.assertEqual(validate_state_dict(raw), [])
        restored = DialogueState.from_dict(raw)
        self.assertEqual(restored.goal.text, "do a long task")
        self.assertEqual(restored.goal.required, ("slot",))
        self.assertEqual(restored.summary().count("\n") < 8, True)
        self.assertNotIn("what did I ask", restored.summary())
        # Old rows without the new fields still migrate.
        old = {"turn": 1, "entities": [], "pending": [
            {"text": "old", "missing": [], "method": ""}]}
        self.assertEqual(validate_state_dict(old), [])
        self.assertEqual(DialogueState.from_dict(old).pending[0].status,
                         "open")


if __name__ == "__main__":
    unittest.main()
