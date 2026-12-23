"""Unit tests for the tau2 adapter's generic pieces.

Run: .venv/bin/python -m pytest bench/tau2/test_tau2_adapter.py -q

These cover the organs that do not need a live tau2 environment: keyword
allocation, spec derivation, value memory, call repetition, the policy
chunker and result summaries.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from agent import RebarAgent, RebarAgentState, _same
from core_py.value_memory import ValueMemory
from engine import _policy_chunks
from specs import allocate_keywords, build_spec, sanitize


def _fn(name, desc="", props=None, required=None):
    return {"name": name, "description": desc,
            "parameters": {"type": "object",
                           "properties": props or {},
                           "required": required or []}}


def test_keywords_are_unique_across_tools():
    names = ["get_user_details", "get_reservation_details", "cancel_reservation",
             "book_reservation", "search_direct_flight",
             "search_onestop_flight"]
    alloc = allocate_keywords(names)
    flat = [k for ks in alloc.values() for k in ks]
    assert len(flat) == len(set(flat)), "a keyword may belong to one tool only"
    assert all(alloc[n] for n in names)


def test_every_tool_keeps_at_least_one_keyword():
    names = ["a_b", "a_c", "a_d"]
    alloc = allocate_keywords(names)
    assert all(alloc[n] for n in names)


def test_spec_maps_arguments_to_typed_fields():
    fn = _fn("cancel_reservation", "Cancel the whole reservation.",
             {"reservation_id": {"type": "string", "description": "The id"},
              "charge": {"type": "number"}}, required=["reservation_id"])
    spec, arg_map, dropped = build_spec(fn, 3, ["cancel"])
    assert spec["name"] == "cancel_reservation"
    assert spec["archive"] == "tau2_3.json"
    assert spec["fields"]["reservation_id"] == "value@reservation_id"
    assert spec["fields"]["charge"] == "number@charge"
    assert arg_map == {"reservation_id": "reservation_id", "charge": "charge"}
    assert dropped == []
    assert "delete" in spec["verbs"]


def test_reserved_argument_names_are_prefixed():
    fn = _fn("get_thing", "", {"id": {"type": "string"}})
    spec, arg_map, _ = build_spec(fn, 0, ["thing"])
    assert spec["fields"]["arg_id"] == "value@id"
    assert arg_map["id"] == "arg_id"


def test_value_memory_fills_missing_argument():
    mem = ValueMemory()
    mem.remember('{"reservation_id": "EHGLP3", "user_id": "emma_1"}')
    args, missing = {}, ["reservation_id"]
    missing = mem.fill(args, missing)
    assert args == {"reservation_id": "EHGLP3"}
    assert missing == []


def test_value_memory_refuses_ambiguous_values():
    mem = ValueMemory()
    mem.remember('{"id": "A1"}')
    mem.remember('{"id": "A2"}')
    args, missing = {}, ["id"]
    assert mem.fill(args, missing) == ["id"]
    assert args == {}


def test_value_memory_matches_anchor_suffix():
    mem = ValueMemory()
    mem.remember('{"id": "W2378156"}')
    args = {}
    mem.fill(args, ["order_id"])
    assert args == {"order_id": "W2378156"}


def test_repeated_request_is_recognized():
    assert _same("I need to cancel EHGLP3", "i need to cancel, EHGLP3!")
    assert not _same("cancel EHGLP3", "cancel EHGLP4")


def test_policy_chunks_split_bullets():
    policy = "# Section\n\nIntro line here.\n- rule one is long enough\n- rule two is long enough\n"
    chunks = _policy_chunks(policy)
    assert any("rule one" in c for c in chunks)
    assert any("rule two" in c for c in chunks)


def test_summary_is_short_and_names_the_tool():
    agent = RebarAgent.__new__(RebarAgent)
    text = agent._summary({"tool": "cancel_reservation",
                           "content": '{"message": "Cancelled", '
                                      '"reservation_id": "EHGLP3"}'})
    assert "cancel reservation" in text
    assert "Cancelled" in text
    assert len(text) < 240


def test_sanitize_makes_registry_names():
    assert sanitize("get-user details!") == "get_user_details"


def test_identifier_candidates_ignore_dates_and_plain_numbers():
    from core_py.argument_binding import identifier_candidates
    text = ("I am Yusuf Rossi, order #W2378156 on 2024-05-15, "
            "reservation EHGLP3, user emma_kim_9957, 42 dollars")
    values = [v for v, _p, _k in identifier_candidates(text)]
    assert "#W2378156" in values
    assert "EHGLP3" in values
    assert "emma_kim_9957" in values
    assert "2024-05-15" not in values
    assert "42" not in values


def test_identifier_binds_to_the_entity_named_beside_it():
    from engine import RebarEngine

    class _E:
        schemas = {"tool": {"parameters": {"properties": {
            "order_id": {"type": "string"},
            "product_id": {"type": "string"}}}}}
        specs = {}

    args, missing = {}, ["order_id", "product_id"]
    RebarEngine._bind_identifiers(_E(), "tool", args, missing,
                                  "order #W2378156 please")
    assert args == {"order_id": "#W2378156"}
    assert missing == ["product_id"]


def test_synth_rows_are_schema_valid_and_schema_only():
    from synth_data import generate_row

    fns = [_fn("cancel_reservation", "Cancel the whole reservation.",
               {"reservation_id": {"type": "string"}}, ["reservation_id"]),
           _fn("get_user_details", "Get the details of a user.",
               {"user_id": {"type": "string"}}, ["user_id"])]
    rng = random.Random(0)
    rows = [generate_row(fns, rng) for _ in range(5)]
    for row in rows:
        assert row["query"]
        name, args = next(iter(row["calls"][0].items()))
        fn = next(f for f in fns if f["name"] == name)
        props = fn["parameters"]["properties"]
        assert set(args) <= set(props), (name, args)
        # the sentence states every value it asks the planner to point at
        for value in args.values():
            assert str(value) in row["query"], (value, row["query"])
