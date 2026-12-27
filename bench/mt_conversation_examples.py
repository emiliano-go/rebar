#!/usr/bin/env python3
"""Smoke-test generic multi-turn dialogue behaviours on synthetic schemas."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)
import bfcl_mt_agent as A


class FakeEnv:
    def __init__(self, *a, **kw):
        self.calls = []
        self.instances = {}
    def execute(self, calls):
        self.calls.extend(calls)
        return [{"ok": True} for _ in calls]


DOCS = [
    {"name": "search_flights", "description": "Search for available flights to a destination.",
     "parameters": {"type": "dict", "properties": {
         "destination": {"type": "string", "description": "destination city"},
         "date": {"type": "string", "description": "travel date"},
         "travel_class": {"type": "string", "description": "flight class"}},
         "required": ["destination"]}, "_class": "TripAPI"},
    {"name": "book_flight", "description": "Book a flight from an origin to a destination.",
     "parameters": {"type": "dict", "properties": {
         "origin": {"type": "string", "description": "departure city"},
         "destination": {"type": "string", "description": "arrival city"}},
         "required": ["origin", "destination"]}, "_class": "TripAPI"},
    {"name": "search_hotels", "description": "Find hotels in a city.",
     "parameters": {"type": "dict", "properties": {
         "city": {"type": "string", "description": "hotel city"},
         "check_in": {"type": "string", "description": "check-in date"},
         "breakfast": {"type": "boolean", "description": "include breakfast"},
         "near_airport": {"type": "boolean", "description": "near the airport"}},
         "required": ["city"]}, "_class": "TripAPI"},
]


def new_agent(docs=DOCS):
    return A.MultiTurnAgent({"id": "conv_0", "involved_classes": ["TripAPI"]},
                            "multi_turn_base", docs)


def calls(steps):
    out = []
    for step in steps:
        for c in step:
            out.append(c)
    return out



def run_examples():
    saved = A.Env
    A.Env = FakeEnv
    try:
        # 1. planning + date/destination carry + hotel near airport
        a = new_agent()
        a.turn("I want to plan a trip to Paris.")
        f = calls(a.turn("Find me a flight for next Friday."))
        h = calls(a.turn("What about a hotel near the airport?"))
        print("TRIP flights", f)
        print("TRIP hotels", h)
        assert f and "search_flights(" in f[0] and "destination='Paris'" in f[0]
        assert "next Friday" in f[0]
        assert h and "search_hotels(" in h[0] and "city='Paris'" in h[0]
        assert "check_in='next Friday'" in h[0] and "near_airport=True" in h[0]

        # 2. missing departure parameter, then standalone city answer
        b = new_agent()
        first = b.turn("Book me a flight to Madrid.")
        print("PENDING first", first, "pending", [str(p) for p in b.pending], "msg", b.last_message)
        assert not calls(first) and b.pending and b.last_message
        second = calls(b.turn("Montevideo."))
        print("PENDING second", second)
        assert second and "book_flight(" in second[0]
        assert "origin='Montevideo'" in second[0] and "destination='Madrid'" in second[0]

        # 3. missing tool: no invented call, explanation instead
        c = new_agent()
        out = c.turn("Cancel my electricity contract.")
        print("MISSING", out, "msg", c.last_message)
        assert not calls(out)
        assert "function" in c.last_message.lower() or "access" in c.last_message.lower()

        # 4. preferences carried into later flight/hotel requests
        d = new_agent()
        d.turn("I prefer economy flights and hotels with breakfast.")
        f2 = calls(d.turn("Let's look at flights to Madrid."))
        h2 = calls(d.turn("Now find me a hotel."))
        print("PREF flights", f2)
        print("PREF hotels", h2)
        assert f2 and "destination='Madrid'" in f2[0] and "travel_class='economy'" in f2[0]
        assert h2 and "city='Madrid'" in h2[0] and "breakfast=True" in h2[0]
        print("ALL CONVERSATION SMOKE TESTS PASSED")
    finally:
        A.Env = saved


if __name__ == "__main__":
    run_examples()
