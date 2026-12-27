import os
import sys
from types import SimpleNamespace
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "tool_system")):
    if path not in sys.path:
        sys.path.insert(0, path)

import bfcl_mt_agent as MT  # noqa: E402


def _method(name, properties, required):
    return MT.Method({
        "name": name,
        "description": name,
        "parameters": {"type": "dict", "properties": properties,
                       "required": required},
    })


def _agent(catalogue, query, state_result=None):
    agent = MT.MultiTurnAgent.__new__(MT.MultiTurnAgent)
    agent.catalogue = catalogue
    agent.turn_text = query
    agent.method = lambda name: catalogue.get(name)
    agent.state = SimpleNamespace(last_result=state_result or {})
    agent.dialogue_state = SimpleNamespace()
    agent.values = SimpleNamespace()
    agent.pending = []
    return agent


class ArgSanitizerTest(unittest.TestCase):
    def setUp(self):
        self._old_sanitizer = os.environ.get("REBAR_MT_ARG_SANITIZER")
        os.environ["REBAR_MT_ARG_SANITIZER"] = "1"

    def tearDown(self):
        if self._old_sanitizer is None:
            os.environ.pop("REBAR_MT_ARG_SANITIZER", None)
        else:
            os.environ["REBAR_MT_ARG_SANITIZER"] = self._old_sanitizer

    def test_repairs_leaked_username_and_password(self):
        method = _method(
            "authenticate_twitter",
            {"username": {"type": "string"},
             "password": {"type": "string"}},
            ["username", "password"])
        agent = _agent({"authenticate_twitter": method},
                       "Log in to Twitter as Carol with password value.")
        call = MT.Call("authenticate_twitter", {
            "username": "Twitter as Carol",
            "password": "open_goals=Log in to",
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args,
                         {"username": "Carol", "password": "value"})

    def test_repairs_result_json_message_and_keeps_state_id(self):
        method = _method(
            "contact_customer_support",
            {"booking_id": {"type": "string"},
             "message": {"type": "string", "description": "message body"}},
            ["booking_id", "message"])
        agent = _agent(
            {"contact_customer_support": method},
            "Contact customer support about that booking with the message item.",
            {"result": {"booking_id": "ID01011"}})
        call = MT.Call("contact_customer_support", {
            "booking_id": "ID01011",
            "message": "{'booking_id': 'ID01011', 'travel_date': '2024-05-12'}",
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["booking_id"], "ID01011")
        self.assertEqual(clean.args["message"], "item")

    def test_repairs_access_token_phrase(self):
        method = _method(
            "get_booking_history",
            {"access_token": {"type": "string"}},
            ["access_token"])
        agent = _agent({"get_booking_history": method},
                       "Show my booking history using access token final.")
        call = MT.Call("get_booking_history",
                       {"access_token": "access token final"})
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["access_token"], "final")

    def test_repairs_access_token_without_token_word(self):
        method = _method(
            "get_booking_history",
            {"access_token": {"type": "string"}},
            ["access_token"])
        agent = _agent({"get_booking_history": method},
                       "Show me my booking history using access value.")
        call = MT.Call("get_booking_history",
                       {"access_token": "open_goals=Show me my"})
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["access_token"], "value")

    def test_repairs_booking_card_and_insurance_args(self):
        method = _method(
            "purchase_insurance",
            {"access_token": {"type": "string"},
             "insurance_type": {"type": "string"},
             "insurance_cost": {"type": "float"},
             "booking_id": {"type": "string"},
             "card_id": {"type": "string"}},
            ["access_token", "insurance_type", "insurance_cost",
             "booking_id", "card_id"])
        agent = _agent(
            {"purchase_insurance": method},
            "Purchase beta insurance for booking ID01018 costing 1.0 "
            "with card ID01018 using access beta.")
        call = MT.Call("purchase_insurance", {
            "access_token": "using access beta",
            "insurance_type": "insurance for booking ID01018",
            "insurance_cost": 1.0,
            "booking_id": "ID01018",
            "card_id": "card ID01018",
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["access_token"], "beta")
        self.assertEqual(clean.args["insurance_type"], "beta")
        self.assertEqual(clean.args["booking_id"], "ID01018")
        self.assertEqual(clean.args["card_id"], "ID01018")

    def test_rederives_explicit_access_token_over_plausible_value(self):
        method = _method(
            "get_credit_card_balance",
            {"access_token": {"type": "string"},
             "card_id": {"type": "string"}},
            ["access_token", "card_id"])
        agent = _agent(
            {"get_credit_card_balance": method},
            "Check the balance on that previous card using access token sample.",
            {"result": {"card_id": "ID01031"}})
        call = MT.Call("get_credit_card_balance", {
            "access_token": "register_credit_card",
            "card_id": "ID01031",
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["access_token"], "sample")

    def test_rederives_message_from_text_clause(self):
        method = _method(
            "contact_customer_support",
            {"booking_id": {"type": "string"},
             "message": {"type": "string", "description": "message body"}},
            ["booking_id", "message"])
        agent = _agent(
            {"contact_customer_support": method},
            "Send customer support a message about that prior booking "
            "with the text value.",
            {"result": {"booking_id": "ID01013"}})
        call = MT.Call("contact_customer_support", {
            "booking_id": "ID01013",
            "message": "that prior booking",
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["message"], "value")

    def test_keeps_state_value_when_query_refers_indirectly(self):
        method = _method(
            "get_user_stats",
            {"username": {"type": "string"}},
            ["username"])
        agent = _agent(
            {"get_user_stats": method},
            "Pull up the stats for that Twitter user you just looked up.",
            {"result": {"username": "Eve"}})
        call = MT.Call("get_user_stats", {"username": "Eve"})
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNotNone(clean)
        self.assertEqual(clean.args["username"], "Eve")

    def test_rejects_unrepairable_leaker(self):
        method = _method(
            "post_tweet",
            {"content": {"type": "string"},
             "tags": {"type": "array"}},
            ["content"])
        agent = _agent({"post_tweet": method},
                       "Show me all the comments on that tweet.")
        call = MT.Call("post_tweet", {
            "content": 'test", "id": 50, "mentions": ["test',
            "tags": ["test"],
        })
        clean = MT.MultiTurnAgent._sanitize_planned_call(
            agent, call, agent.turn_text)
        self.assertIsNone(clean)


if __name__ == "__main__":
    unittest.main()
