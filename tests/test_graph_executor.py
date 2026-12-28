"""Tests for organ.graph.executor and organ.graph.journal, with fake operations only."""

import logging

import pytest

from organ.graph.contracts import ObservationRef, PlanDelta, TaskNode
from organ.graph.errors import GraphError, SchemaError, ReplayMiss
from organ.graph.executor import Budgets, Catalogue, Executor, Operation, OrganResult
from organ.graph.journal import Journal, replay_catalogue
from organ.graph.store import EvidenceStore

OBJ = {"type": "object", "additionalProperties": True}


def make_op(name, handler, access="read", parameters=None, producer="fake"):
    return Operation(name=name, parameters=parameters or OBJ, access=access,
                     invoke=handler, producer=producer)


class Counting:
    """Organ stub that records each call and returns scripted results."""

    def __init__(self, *results, default=None):
        self.calls = []
        self._results = list(results)
        self._default = default

    def __call__(self, args):
        self.calls.append(args)
        if self._results:
            return self._results.pop(0)
        return self._default or OrganResult("done", value={"echo": args})


def node(node_id, op, args=None, inputs=None, depends=(), access="read", key=None):
    return TaskNode(id=node_id, operation=op, arguments=args or {}, inputs=inputs or {},
                    depends_on=tuple(depends), access=access, idempotency_key=key)


def delta(*nodes, step=0, turn="t1"):
    return PlanDelta(turn_id=turn, planner_step=step, add_nodes=tuple(nodes))


def executor(ops, budgets=Budgets(), confirmed=None, clock=lambda: 0.0, journal=None,
             store=None):
    return Executor(Catalogue(ops), store or EvidenceStore(), budgets=budgets,
                    confirmed=confirmed, clock=clock, journal=journal)


# ---------- Catalogue ----------

def test_catalogue_rejects_duplicate_names():
    with pytest.raises(GraphError) as exc:
        Catalogue([make_op("a", Counting()), make_op("a", Counting())])
    assert exc.value.reason == "duplicate_operation"


def test_catalogue_checks_every_parameter_schema():
    bad = {"type": "object", "anyOf": []}
    with pytest.raises(SchemaError) as exc:
        Catalogue([make_op("ok", Counting()), make_op("bad", Counting(), parameters=bad)])
    assert exc.value.reason == "unsupported_keyword"


def test_catalogue_rejects_bad_access():
    with pytest.raises(GraphError) as exc:
        Catalogue([Operation("a", OBJ, "delete", Counting())])
    assert exc.value.reason == "invalid_access"


# ---------- Delta validation: nothing runs when a rule is violated ----------

def _assert_rejected(ex, reason, *deltas):
    with pytest.raises(GraphError) as exc:
        for d in deltas:
            ex.execute(d)
    assert exc.value.reason == reason


def test_unknown_operation_runs_nothing():
    ok = Counting()
    ex = executor([make_op("a", ok)])
    _assert_rejected(ex, "unknown_operation", delta(node("n1", "a"), node("n2", "ghost")))
    assert ok.calls == []
    assert ex.observations == {}


def test_access_mismatch():
    ex = executor([make_op("a", Counting(), access="read")])
    _assert_rejected(ex, "access_mismatch", delta(node("n1", "a", access="write")))


def test_duplicate_node_id_across_deltas():
    ex = executor([make_op("a", Counting())])
    _assert_rejected(ex, "duplicate_node_id", delta(node("n1", "a")),
                     delta(node("n1", "a", args={"q": 2}), turn="t2", step=1))


def test_unknown_dependency():
    ex = executor([make_op("a", Counting())])
    _assert_rejected(ex, "unknown_dependency", delta(node("n1", "a", depends=("ghost",))))


def test_dependency_on_earlier_delta_is_allowed():
    ex = executor([make_op("a", Counting())])
    ex.execute(delta(node("n1", "a")))
    out = ex.execute(delta(node("n2", "a", args={"q": 2}, depends=("n1",)), turn="t2", step=1))
    assert [o.status for o in out] == ["done"]


def test_dependency_cycle():
    ex = executor([make_op("a", Counting())])
    _assert_rejected(ex, "dependency_cycle",
                     delta(node("n1", "a", depends=("n2",)), node("n2", "a", depends=("n1",))))


def test_too_many_operations():
    ops = [make_op(f"o{i}", Counting()) for i in range(4)]
    ex = executor(ops)
    _assert_rejected(ex, "too_many_operations",
                     delta(*(node(f"n{i}", f"o{i}") for i in range(4))))


def test_too_many_operations_respects_budget_setting():
    ops = [make_op(f"o{i}", Counting()) for i in range(2)]
    ex = executor(ops, budgets=Budgets(max_distinct_operations_per_delta=1))
    _assert_rejected(ex, "too_many_operations", delta(node("n0", "o0"), node("n1", "o1")))


def test_fanout_exceeded():
    ex = executor([make_op("a", Counting())], budgets=Budgets(max_fanout=2))
    _assert_rejected(ex, "fanout_exceeded",
                     delta(node("n1", "a", args={"i": 1}), node("n2", "a", args={"i": 2}),
                           node("n3", "a", args={"i": 3})))


def test_write_fanout():
    w = make_op("w", Counting(), access="write")
    ex = executor([w], confirmed={"k1", "k2"})
    _assert_rejected(ex, "write_fanout",
                     delta(node("w1", "w", access="write", key="k1"),
                           node("w2", "w", access="write", key="k2")))


def test_planner_budget():
    ex = executor([make_op("a", Counting())], budgets=Budgets(max_planner_steps=1))
    ex.execute(delta(node("n1", "a")))
    _assert_rejected(ex, "planner_budget", delta(node("n2", "a", args={"q": 2}), step=1))


def test_read_budget_within_one_delta():
    ex = executor([make_op("a", Counting())], budgets=Budgets(max_read_calls=2))
    _assert_rejected(ex, "read_budget",
                     delta(*(node(f"n{i}", "a", args={"i": i}) for i in range(3))))


def test_read_budget_across_deltas():
    ex = executor([make_op("a", Counting())], budgets=Budgets(max_read_calls=2))
    ex.execute(delta(node("n1", "a", args={"i": 1}), node("n2", "a", args={"i": 2})))
    _assert_rejected(ex, "read_budget",
                     delta(node("n3", "a", args={"i": 3}), turn="t2", step=1))


# ---------- Run-time rules ----------

def test_nodes_run_in_dependency_order_stable():
    ops = [make_op("a", Counting())]
    ex = executor(ops)
    out = ex.execute(delta(node("x", "a", args={"v": 1}, depends=("y",)),
                           node("y", "a", args={"v": 2}),
                           node("z", "a", args={"v": 3})))
    assert [o.node_id for o in out] == ["y", "x", "z"]


def test_dependency_not_done_blocks():
    a = Counting(OrganResult("missing", reason="nothing_found"))
    b = Counting()
    ex = executor([make_op("a", a), make_op("b", b)])
    out = ex.execute(delta(node("n1", "a"), node("n2", "b", args={"q": 1}, depends=("n1",))))
    assert out[1].status == "blocked"
    assert out[1].reason == "dependency_not_done"
    assert b.calls == []


def test_input_ref_resolves_dict_and_list_path():
    src = Counting(OrganResult("done", value={"items": [{"n": 5}]}))
    seen = Counting()
    params = {"type": "object", "properties": {"x": {"type": "integer"}}}
    ex = executor([make_op("src", src), make_op("dst", seen, parameters=params)])
    inputs = {"x": ObservationRef("n1", ("items", "0", "n"))}
    out = ex.execute(delta(node("n1", "src"), node("n2", "dst", inputs=inputs, depends=("n1",))))
    assert out[1].status == "done"
    assert seen.calls == [{"x": 5}]


def test_input_path_missing():
    src = Counting(OrganResult("done", value={"a": 1}))
    ex = executor([make_op("src", src), make_op("dst", Counting())])
    inputs = {"x": ObservationRef("n1", ("nope",))}
    out = ex.execute(delta(node("n1", "src"), node("n2", "dst", inputs=inputs, depends=("n1",))))
    assert (out[1].status, out[1].reason) == ("missing", "input_path_missing")


def test_list_index_out_of_range_is_missing():
    src = Counting(OrganResult("done", value={"items": [1]}))
    ex = executor([make_op("src", src), make_op("dst", Counting())])
    inputs = {"x": ObservationRef("n1", ("items", "3"))}
    out = ex.execute(delta(node("n1", "src"), node("n2", "dst", inputs=inputs, depends=("n1",))))
    assert (out[1].status, out[1].reason) == ("missing", "input_path_missing")


def test_argument_conflict():
    src = Counting(OrganResult("done", value=1))
    params = {"type": "object", "properties": {"x": {"type": "integer"}}}
    ex = executor([make_op("src", src), make_op("dst", Counting(), parameters=params)])
    inputs = {"x": ObservationRef("n1", ())}
    out = ex.execute(delta(node("n1", "src"),
                           node("n2", "dst", args={"x": 1}, inputs=inputs, depends=("n1",))))
    assert (out[1].status, out[1].reason) == ("failed", "argument_conflict")


def test_schema_failure_reports_schema_reason():
    src = Counting(OrganResult("done", value="text"))
    params = {"type": "object", "properties": {"x": {"type": "integer"}}}
    dst = Counting()
    ex = executor([make_op("src", src), make_op("dst", dst, parameters=params)])
    inputs = {"x": ObservationRef("n1", ())}
    out = ex.execute(delta(node("n1", "src"), node("n2", "dst", inputs=inputs, depends=("n1",))))
    assert (out[1].status, out[1].reason) == ("failed", "wrong_type")
    assert dst.calls == []


def test_write_without_key_needs_confirmation():
    w = Counting()
    ex = executor([make_op("w", w, access="write")])
    out = ex.execute(delta(node("w1", "w", access="write")))
    assert (out[0].status, out[0].reason) == ("blocked", "needs_confirmation")
    assert w.calls == []


def test_write_with_unconfirmed_key_needs_confirmation():
    w = Counting()
    ex = executor([make_op("w", w, access="write")], confirmed={"other"})
    out = ex.execute(delta(node("w1", "w", access="write", key="k1")))
    assert out[0].reason == "needs_confirmation"
    assert w.calls == []


def test_confirmed_write_runs_once_then_duplicate_is_blocked():
    w = Counting(OrganResult("done", value="ok"))
    ex = executor([make_op("w", w, access="write")], confirmed={"k1"})
    first = ex.execute(delta(node("w1", "w", access="write", key="k1")))
    second = ex.execute(delta(node("w2", "w", access="write", key="k1"), turn="t2", step=1))
    assert first[0].status == "done"
    assert (second[0].status, second[0].reason) == ("blocked", "duplicate_write")
    assert len(w.calls) == 1


def test_failed_write_is_never_retried():
    w = Counting(OrganResult("failed", reason="timeout", transient=True))
    ex = executor([make_op("w", w, access="write")], confirmed={"k1"})
    out = ex.execute(delta(node("w1", "w", access="write", key="k1")))
    assert (out[0].status, out[0].reason) == ("failed", "timeout")
    assert len(w.calls) == 1


def test_transient_read_failure_retried_exactly_once_then_done():
    r = Counting(OrganResult("failed", reason="timeout", transient=True),
                 OrganResult("done", value=42))
    ex = executor([make_op("r", r)])
    out = ex.execute(delta(node("n1", "r")))
    assert out[0].status == "done" and out[0].value == 42
    assert len(r.calls) == 2


def test_transient_read_failure_retried_only_once():
    always = OrganResult("failed", reason="timeout", transient=True)
    r = Counting(always, always, always)
    ex = executor([make_op("r", r)])
    out = ex.execute(delta(node("n1", "r")))
    assert (out[0].status, out[0].reason) == ("failed", "timeout")
    assert len(r.calls) == 2


def test_non_transient_failure_not_retried():
    r = Counting(OrganResult("failed", reason="bad_input"))
    ex = executor([make_op("r", r)])
    out = ex.execute(delta(node("n1", "r")))
    assert (out[0].status, out[0].reason) == ("failed", "bad_input")
    assert len(r.calls) == 1


def test_repeated_read_across_deltas_is_blocked():
    r = Counting()
    ex = executor([make_op("r", r)])
    ex.execute(delta(node("n1", "r", args={"q": "x"})))
    out = ex.execute(delta(node("n2", "r", args={"q": "x"}), turn="t2", step=1))
    assert (out[0].status, out[0].reason) == ("blocked", "repeated_call")
    assert len(r.calls) == 1


def test_repeated_read_detected_by_canonical_json():
    r = Counting()
    ex = executor([make_op("r", r)])
    out = ex.execute(delta(node("n1", "r", args={"a": 1, "b": 2}),
                           node("n2", "r", args={"b": 2, "a": 1})))
    assert (out[1].status, out[1].reason) == ("blocked", "repeated_call")
    assert len(r.calls) == 1


def test_organ_exception_recorded_and_logged(caplog):
    def boom(args):
        raise ValueError("boom")

    ex = executor([make_op("r", boom)])
    with caplog.at_level(logging.ERROR):
        out = ex.execute(delta(node("n1", "r")))
    assert (out[0].status, out[0].reason) == ("failed", "organ_exception")
    assert ex.exception_count == 1
    assert any(rec.levelno == logging.ERROR for rec in caplog.records)


def test_replay_miss_propagates_not_organ_exception():
    def miss(args):
        raise ReplayMiss("replay_miss", "nothing recorded")

    ex = executor([make_op("r", miss)])
    with pytest.raises(GraphError) as exc:
        ex.execute(delta(node("n1", "r")))
    assert exc.value.reason == "replay_miss"
    assert ex.exception_count == 0


@pytest.mark.parametrize("bad", [
    {"not": "a result"},
    OrganResult("weird"),
    OrganResult("done", reason="should be empty"),
    OrganResult("failed"),
    OrganResult("missing", reason="   "),
    OrganResult("done", value=object()),
    OrganResult("done", value=float("nan")),
    OrganResult("done", transient="yes"),
    OrganResult("done", evidence=[("text", "x", None)]),
    OrganResult("done", evidence=(("nope", "x", None),)),
    OrganResult("done", evidence=(("derived", "x", None),)),
    OrganResult("done", evidence=(("text", "x", "not-a-dict"),)),
    OrganResult("done", evidence=(("text", object(), None),)),
    OrganResult("done", evidence=(("text", "x"),)),
])
def test_invalid_results_fail_with_invalid_result(bad):
    store = EvidenceStore()
    ex = executor([make_op("r", lambda args: bad)], store=store)
    out = ex.execute(delta(node("n1", "r")))
    assert (out[0].status, out[0].reason) == ("failed", "invalid_result")
    assert out[0].value is None
    assert store.items() == []


def test_evidence_stored_with_provenance_and_ids_observed():
    store = EvidenceStore()
    res = OrganResult("done", value={"v": 1},
                      evidence=(("record", {"v": 1}, {"source": "db"}),
                                ("number", 1, None)))
    ex = executor([make_op("r", lambda args: res)], store=store)
    out = ex.execute(delta(node("n1", "r")))
    assert out[0].evidence_ids == ("ev_1", "ev_2")
    item = store.get("ev_1")
    assert item["produced_by"] == "n1"
    assert item["source"] == {"source": "db"}
    assert store.get("ev_2")["source"] is None


def test_tuple_value_is_normalised_to_json():
    ex = executor([make_op("r", lambda args: OrganResult("done", value=(1, 2)))])
    out = ex.execute(delta(node("n1", "r")))
    assert out[0].value == [1, 2]


def test_call_ids_producer_and_latency_from_clock():
    ticks = iter([1.0, 1.25, 2.0, 1.5])
    ex = executor([make_op("r", Counting(), producer="pdb")], clock=lambda: next(ticks))
    out = ex.execute(delta(node("n1", "r"), node("n2", "r", args={"q": 2})))
    assert [o.call_id for o in out] == ["call_1", "call_2"]
    assert [o.latency_ms for o in out] == [250, 0]
    assert out[0].producer == "pdb"


def test_observations_property_is_a_copy():
    ex = executor([make_op("r", Counting())])
    ex.execute(delta(node("n1", "r")))
    snapshot = ex.observations
    snapshot.clear()
    assert set(ex.observations) == {"n1"}


def test_observations_are_stored_by_node_id():
    ex = executor([make_op("r", Counting())])
    ex.execute(delta(node("n1", "r")))
    assert ex.observations["n1"].status == "done"


# ---------- End-to-end fixtures ----------

def test_e2e_lookup_then_calculate_with_input_ref():
    lookup = make_op("lookup", lambda args: OrganResult(
        "done", value={"value": 7}, evidence=(("record", {"value": 7}, None),)))
    calc_params = {"type": "object", "properties": {"x": {"type": "integer"}},
                   "required": ["x"]}
    calc = make_op("calculate", lambda args: OrganResult("done", value={"result": args["x"] * 2}),
                   parameters=calc_params)
    lookup_params = {"type": "object", "properties": {"key": {"type": "string"}}}
    ex = executor([make_op("lookup", lookup.invoke, parameters=lookup_params), calc])
    out = ex.execute(delta(
        node("a", "lookup", args={"key": "seven"}),
        node("b", "calculate", inputs={"x": ObservationRef("a", ("value",))}, depends=("a",)),
    ))
    assert [o.status for o in out] == ["done", "done"]
    assert out[1].value == {"result": 14}
    assert out[0].evidence_ids == ("ev_1",)


def test_e2e_list_then_count():
    listing = make_op("list", lambda args: OrganResult("done", value={"items": [4, 5, 6]}))
    count = make_op("count", lambda args: OrganResult("done", value={"count": len(args["items"])}),
                    parameters={"type": "object",
                                "properties": {"items": {"type": "array",
                                                         "items": {"type": "integer"}}},
                                "required": ["items"]})
    ex = executor([listing, count])
    out = ex.execute(delta(
        node("l", "list"),
        node("c", "count", inputs={"items": ObservationRef("l", ("items",))}, depends=("l",)),
    ))
    assert out[1].value == {"count": 3}


def test_e2e_five_call_read_only_fanout():
    seen = []

    def lookup(args):
        seen.append(args["key"])
        return OrganResult("done", value={"key": args["key"]})

    params = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    ex = executor([make_op("lookup", lookup, parameters=params)])
    out = ex.execute(delta(*(node(f"n{i}", "lookup", args={"key": f"k{i}"}) for i in range(5))))
    assert [o.status for o in out] == ["done"] * 5
    assert [o.call_id for o in out] == [f"call_{i}" for i in range(1, 6)]
    assert seen == [f"k{i}" for i in range(5)]


# ---------- Journal and replay ----------

def _run_session(catalogue, journal=None):
    """A multi-delta session covering retry, exception, invalid result and a dependency chain."""
    ex = Executor(catalogue, EvidenceStore(), clock=lambda: 0.0, journal=journal)
    outs = [
        ex.execute(delta(node("a", "flaky", args={"q": 1}),
                         node("b", "boom", args={"q": 2}),
                         node("c", "bad", args={"q": 3}))),
        ex.execute(delta(node("d", "lookup", args={"key": "seven"}),
                         node("e", "calc", inputs={"x": ObservationRef("d", ("value",))},
                              depends=("d",)),
                         turn="t1", step=1)),
    ]
    return ex, outs


def _catalogue():
    flaky_results = iter([OrganResult("failed", reason="timeout", transient=True),
                          OrganResult("done", value={"value": 7},
                                      evidence=(("record", {"value": 7}, {"src": "x"}),))])

    def flaky(args):
        return next(flaky_results)

    def boom(args):
        raise ValueError("organ broke")

    def bad(args):
        return {"not": "an OrganResult"}

    def lookup(args):
        return OrganResult("done", value={"value": 7})

    def calc(args):
        return OrganResult("done", value={"result": args["x"] * 2})

    calc_params = {"type": "object", "properties": {"x": {"type": "integer"}}}
    return Catalogue([
        make_op("flaky", flaky),
        make_op("boom", boom),
        make_op("bad", bad),
        make_op("lookup", lookup),
        make_op("calc", calc, parameters=calc_params),
    ])


def _strip_latency(observations):
    return [{k: v for k, v in o.items() if k != "latency_ms"} for o in observations]


def test_journal_records_delta_calls_and_observations():
    journal = Journal()
    _run_session(_catalogue(), journal)
    assert len(journal) == 2
    first = journal.records[0]
    assert first["delta"]["add_nodes"][0]["id"] == "a"
    outcomes = [c["outcome"] for c in first["calls"]]
    assert outcomes == ["result", "result", "raised", "invalid"]
    assert [o["node_id"] for o in first["observations"]] == ["a", "b", "c"]


def test_journal_jsonl_round_trip():
    journal = Journal()
    _run_session(_catalogue(), journal)
    text = journal.to_jsonl()
    assert text.count("\n") == 2
    assert Journal.from_jsonl(text).records == journal.records


def test_journal_from_jsonl_rejects_malformed_input():
    with pytest.raises(GraphError) as exc:
        Journal.from_jsonl("not json\n")
    assert exc.value.reason == "invalid_journal"
    with pytest.raises(GraphError):
        Journal.from_jsonl('{"delta": {}}\n')


def test_replay_reproduces_observations_except_latency():
    journal = Journal()
    _, orig_outs = _run_session(_catalogue(), journal)
    replay_journal = Journal.from_jsonl(journal.to_jsonl())
    replay_ex, replay_outs = _run_session(replay_catalogue(replay_journal, _catalogue()))
    assert _strip_latency([o.to_dict() for o in sum(replay_outs, [])]) == \
        _strip_latency([o.to_dict() for o in sum(orig_outs, [])])
    assert replay_ex.exception_count == 1


def test_replay_matches_store_and_exception_count():
    journal = Journal()
    orig_store = EvidenceStore()
    orig = Executor(_catalogue(), orig_store, journal=journal)
    orig.execute(delta(node("a", "flaky", args={"q": 1}), node("b", "boom", args={"q": 2}),
                       node("c", "bad", args={"q": 3})))
    replay_store = EvidenceStore()
    replay = Executor(replay_catalogue(Journal.from_jsonl(journal.to_jsonl()), _catalogue()),
                      replay_store)
    replay.execute(delta(node("a", "flaky", args={"q": 1}), node("b", "boom", args={"q": 2}),
                         node("c", "bad", args={"q": 3})))
    assert replay.exception_count == orig.exception_count == 1
    assert replay_store.items() == orig_store.items()
    assert replay.observations["b"].reason == "organ_exception"
    assert replay.observations["c"].reason == "invalid_result"


def test_replay_miss_raises_and_is_not_organ_exception():
    replay = Executor(replay_catalogue(Journal(), _catalogue()), EvidenceStore())
    with pytest.raises(GraphError) as exc:
        replay.execute(delta(node("n1", "lookup", args={"key": "unseen"})))
    assert exc.value.reason == "replay_miss"
    assert replay.exception_count == 0


def test_replay_miss_when_arguments_differ():
    journal = Journal()
    Executor(_catalogue(), EvidenceStore(), journal=journal).execute(
        delta(node("n1", "lookup", args={"key": "a"})))
    replay = Executor(replay_catalogue(journal, _catalogue()), EvidenceStore())
    with pytest.raises(GraphError) as exc:
        replay.execute(delta(node("n1", "lookup", args={"key": "b"})))
    assert exc.value.reason == "replay_miss"


def test_replay_of_fanout_matches_original():
    def lookup(args):
        return OrganResult("done", value={"key": args["key"]})

    params = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
    catalogue = Catalogue([make_op("lookup", lookup, parameters=params)])
    fan = delta(*(node(f"n{i}", "lookup", args={"key": f"k{i}"}) for i in range(5)))
    journal = Journal()
    orig = Executor(catalogue, EvidenceStore(), journal=journal).execute(fan)
    replay = Executor(replay_catalogue(Journal.from_jsonl(journal.to_jsonl()), catalogue),
                      EvidenceStore()).execute(fan)
    assert _strip_latency([o.to_dict() for o in replay]) == \
        _strip_latency([o.to_dict() for o in orig])


def test_organ_graph_error_is_recorded_not_propagated():
    """Only a replay miss may escape: any other organ error is a typed failure."""
    from organ.graph.contracts import PlanDelta, TaskNode
    from organ.graph.errors import StoreError
    from organ.graph.executor import Catalogue, Executor, Operation
    from organ.graph.store import EvidenceStore

    def broken(args):
        raise StoreError("unknown_id", "organ-internal")

    executor = Executor(Catalogue([Operation("b", {"type": "object"}, "read", broken)]),
                        EvidenceStore())
    obs = executor.execute(PlanDelta("t", 0, (TaskNode("n", "b", {}),)))
    assert (obs[0].status, obs[0].reason) == ("failed", "organ_exception")
    assert executor.exception_count == 1
