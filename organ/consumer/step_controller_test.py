#!/usr/bin/env python3
"""Gates for the verified step controller: ledger, bus, decisions, planner.

Pure Python on purpose: every case is a hand-built ledger, schema or evidence
text, so a failure names the rule (provenance, observation contract, dedupe,
repair cap, step cap, allocation) rather than a tool-server round trip.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from organ.consumer import step_controller as SC  # noqa: E402
from tool_system import bfcl_step_adapter as BSA  # noqa: E402


def schema(props, required=None):
    return {"type": "dict", "properties": props,
            "required": list(required or [])}


def env(**kw):
    """Set env vars for one test and return the saved values."""
    saved = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    return saved


def restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


class LedgerTest(unittest.TestCase):
    def test_slot_needs_a_value_and_a_source(self):
        st = SC.StepState(goal="q", pending=["x"])
        with self.assertRaises(ValueError):
            st.resolve("x", "", "user_span")
        with self.assertRaises(ValueError):
            st.resolve("x", "v", "")
        with self.assertRaises(ValueError):
            st.resolve("x", "v", "guess")
        self.assertEqual(st.unresolved(), ["x"])
        st.resolve("x", "v", "user_span")
        self.assertEqual(st.unresolved(), [])
        self.assertEqual(st.coverage(), 1.0)
        self.assertEqual(st.slot("x").source, "user_span")

    def test_empty_observation_never_completes_a_step(self):
        st = SC.StepState(goal="q")
        obs = st.observe(0, "ok", "   ", {})
        self.assertEqual(obs.kind, SC.Observation.EMPTY)
        self.assertFalse(obs.usable())
        self.assertFalse(st.observation_ok())
        st.observe(1, "ok", "3 apples", {})
        self.assertTrue(st.observation_ok())

    def test_non_ok_observation_is_not_usable(self):
        st = SC.StepState(goal="q")
        for kind in ("error", "malformed", "inconsistent"):
            obs = st.observe(0, kind, "something", {"a": 1})
            self.assertFalse(obs.usable(), kind)

    def test_attempts_are_keyed_by_call_not_by_label(self):
        st = SC.StepState(goal="q")
        a = SC.Step(0, "lookup", (("topic", "car"),))
        b = SC.Step(1, "lookup", (("topic", "car"),))
        self.assertEqual(st.attempt(a), 1)
        self.assertEqual(st.attempt(b), 2)   # same call key, new label
        self.assertTrue(st.seen(b))
        self.assertEqual(st.tries(a), 2)

    def test_semantic_key_ignores_step_order_and_phrasing(self):
        a = SC.StepState(goal="How many bikes do I own?")
        a.resolve("count", "2", "obs:0")
        b = SC.StepState(goal="how many bikes do i own")
        b.resolve("count", "2", "obs:3")
        self.assertEqual(a.semantic_key(), b.semantic_key())
        b.resolve("when", "2023", "obs:4")
        self.assertNotEqual(a.semantic_key(), b.semantic_key())

    def test_key_with_projects_a_candidate(self):
        st = SC.StepState(goal="q", pending=["count", "date"])
        key = st.key_with(("count",))
        self.assertIn(("count", "<candidate>"), key[1])
        self.assertEqual(key[2], ("date",))

    def test_render_and_roundtrip(self):
        st = SC.StepState(goal="how many", pending=["count"])
        st.resolve("place", "garage", "record:r1")
        st.observe(0, "ok", "two bikes in the garage", {})
        text = st.render()
        self.assertIn("goal: how many", text)
        self.assertIn("place = garage", text)
        self.assertIn("[record:r1]", text)
        self.assertIn("pending: count", text)
        back = SC.StepState.from_dict(st.to_dict())
        self.assertEqual(back.goal, st.goal)
        self.assertEqual(back.slot("place"), st.slot("place"))
        self.assertEqual(back.last_obs.text, st.last_obs.text)


class BusTest(unittest.TestCase):
    def test_fold_prefers_fail_then_unknown(self):
        v = SC._verdict([SC.Check("a", "-", SC.PASS, "", "schema"),
                         SC.Check("b", "-", SC.UNKNOWN, "", "schema")])
        self.assertEqual(v.decision, SC.ASK)
        v = SC._verdict([SC.Check("a", "-", SC.PASS, "", "schema"),
                         SC.Check("b", "-", SC.FAIL, "bad", "schema")])
        self.assertEqual(v.decision, SC.REJECT)
        v = SC._verdict([SC.Check("a", "-", SC.PASS, "", "schema")])
        self.assertEqual(v.decision, SC.ACCEPT)

    def test_a_typed_repair_changes_the_decision(self):
        v = SC._verdict([SC.Check("type", "n", SC.FAIL, "not int", "schema",
                                  repair={"n": 5})])
        self.assertEqual(v.decision, SC.REPAIR)
        self.assertEqual(v.repair, {"n": 5})

    def test_confidence_weights_deterministic_above_heuristic(self):
        det = SC._verdict([SC.Check("a", "-", SC.PASS, "", "schema")])
        heur = SC._verdict([SC.Check("a", "-", SC.PASS, "", "question")])
        self.assertEqual(det.confidence, 1.0)
        self.assertEqual(heur.confidence, 1.0)
        mixed = SC._verdict([SC.Check("a", "-", SC.PASS, "", "schema"),
                             SC.Check("b", "-", SC.FAIL, "", "question")])
        self.assertLessEqual(mixed.confidence, 0.25)

    def test_ablation_drops_a_named_check(self):
        bus = SC.VerifierBus()
        bus.register("always", lambda target, **kw: [
            SC.Check("always", "-", SC.PASS, "", "schema")])
        self.assertEqual(bus.verify("x").decision, SC.ACCEPT)
        self.assertEqual(bus.without("always").checks, {})

    def test_step_bus_refutes_unusable_observation(self):
        st = SC.StepState(goal="q")
        step = SC.Step(0, "lookup", ())
        obs = st.observe(0, "empty", "", {})
        v = SC.VerifierBus().verify_step(st, step, obs)
        self.assertEqual(v.decision, SC.REJECT)
        self.assertIn("observation", [c.rule for c in v.failures()])

    def test_step_bus_refutes_a_third_identical_attempt(self):
        st = SC.StepState(goal="q")
        step = SC.Step(0, "lookup", ())
        for _ in range(3):
            st.attempt(step)
        obs = st.observe(0, "ok", "x", {})
        v = SC.VerifierBus().verify_step(st, step, obs)
        self.assertIn("retry-cap", [c.rule for c in v.failures()])


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.ctl = SC.Controller()

    def test_pass_with_pending_accepts(self):
        st = SC.StepState(goal="q", pending=["x"])
        dec = self.ctl.decide(st, SC.BusVerdict(SC.ACCEPT))
        self.assertEqual(dec.action, SC.ACCEPT)

    def test_pass_with_nothing_pending_stops(self):
        st = SC.StepState(goal="q")
        dec = self.ctl.decide(st, SC.BusVerdict(SC.ACCEPT))
        self.assertEqual(dec.action, SC.STOP)

    def test_refutation_with_repair_repairs_once_per_state(self):
        st = SC.StepState(goal="q", pending=["x"])
        v = SC.BusVerdict(SC.REPAIR, repair={"x": 1})
        self.assertEqual(self.ctl.decide(st, v).action, SC.REPAIR)
        self.assertEqual(self.ctl.decide(st, v).action, SC.REPAIR)
        self.assertEqual(self.ctl.decide(st, v).action, SC.STOP)

    def test_refutation_without_repair_stops(self):
        st = SC.StepState(goal="q", pending=["x"])
        dec = self.ctl.decide(st, SC.BusVerdict(SC.REJECT, reason="bad"))
        self.assertEqual(dec.action, SC.STOP)
        self.assertEqual(dec.reason, "bad")

    def test_missing_required_value_asks(self):
        st = SC.StepState(goal="q", pending=["x"])
        dec = self.ctl.decide(st, SC.BusVerdict(SC.ASK, reason="required"))
        self.assertEqual(dec.action, SC.ASK)

    def test_step_cap_forces_stop(self):
        st = SC.StepState(goal="q", pending=["x"], step=3)
        dec = self.ctl.decide(st, SC.BusVerdict(SC.ACCEPT))
        self.assertEqual(dec.action, SC.STOP)


class PlannerTest(unittest.TestCase):
    def _state(self):
        return SC.StepState(goal="how many bikes?", pending=["count", "date"])

    def test_call_key_is_never_repeated(self):
        st = self._state()
        c = SC.Candidate(op="lookup", args={"q": "bikes"})
        st.attempt(c.step())
        self.assertEqual(SC.BoundedPlanner().prioritize(st, [c]), [])

    def test_semantic_dedupe_counts_paraphrases_once(self):
        st = self._state()
        p = SC.BoundedPlanner(max_per_state=1)
        same = [SC.Candidate(op="lookup", args={"q": "bikes"}),
                SC.Candidate(op="lookup", args={"q": "bicycles"})]
        # both resolve the same slot, so they are one semantic state
        same = [SC.Candidate(op=c.op, args=c.args, resolves=("count",))
                for c in same]
        self.assertEqual(len(p.prioritize(st, same)), 1)

    def test_priority_orders_by_influence_times_gain_over_cost(self):
        st = self._state()
        low = SC.Candidate(op="lookup", args={"q": "a"}, resolves=(),
                           influence=0.1, cost=1.0)
        high = SC.Candidate(op="lookup", args={"q": "b"}, resolves=("count",),
                            influence=0.9, cost=1.0)
        order = SC.BoundedPlanner().prioritize(st, [low, high])
        self.assertEqual([c.args["q"] for c in order], ["b", "a"])

    def test_influence_is_measured_not_assumed(self):
        p = SC.BoundedPlanner()
        cand = SC.Candidate(op="lookup", args={"q": "a"})
        alts = [SC.Candidate(op="lookup", args={"q": "b"}),
                SC.Candidate(op="lookup", args={"q": "c"})]
        probe = lambda c: "answer" if c.args["q"] == "a" else "other"
        self.assertEqual(p.influence(SC.StepState(), cand, alts, probe), 1.0)
        probe2 = lambda c: "same"
        self.assertEqual(p.influence(SC.StepState(), cand, alts, probe2), 0.0)
        self.assertEqual(p.influence(SC.StepState(), cand, [], probe), 0.0)

    def test_run_stops_at_the_cap(self):
        st = self._state()
        cands = [SC.Candidate(op="lookup", args={"q": str(i)},
                              resolves=()) for i in range(10)]
        calls = []

        def execute(c, s):
            calls.append(c.args["q"])
            return ("ok", "v", {}, ())

        bus = SC.VerifierBus()
        log = SC.BoundedPlanner().run(st, cands, execute, bus, SC.Controller())
        self.assertLessEqual(len(calls), 3)
        self.assertEqual(st.step, len(calls))
        self.assertEqual(len(log), len(calls))

    def test_run_repairs_with_a_different_call(self):
        st = self._state()
        cand = SC.Candidate(op="lookup", args={"q": "a"}, resolves=("count",))
        calls = []

        def execute(c, s):
            calls.append(c.op)
            if c.op == "lookup":
                return ("inconsistent", "bad", {}, ())
            return ("ok", "fixed", {}, ("count",))

        ctl = SC.Controller()
        # first verdict refutes with a repair, second accepts
        bus = SC.VerifierBus()
        seq = [SC.BusVerdict(SC.REPAIR, repair={"q": "b"}), SC.BusVerdict(SC.ACCEPT)]
        bus.verify_step = lambda st, step, obs: seq.pop(0)
        log = SC.BoundedPlanner().run(st, [cand], execute, bus, ctl)
        self.assertEqual(calls, ["lookup", "repair"])
        self.assertEqual(log[-1]["cand"], "repair")


class SelectionTest(unittest.TestCase):
    def test_verified_beats_unverified_even_if_cheaper(self):
        bad = SC.Scored("x", "bad", [SC.Check("a", "-", SC.FAIL, "", "schema")],
                        coverage=0.0, cost=0.1)
        good = SC.Scored("y", "good", [SC.Check("a", "-", SC.PASS, "", "schema")],
                         coverage=1.0, cost=2.0)
        self.assertEqual(SC.select_final([bad, good]).value, "y")

    def test_tie_goes_to_the_cheaper_candidate(self):
        a = SC.Scored("a", "a", [], coverage=1.0, cost=2.0)
        b = SC.Scored("b", "b", [], coverage=1.0, cost=1.0)
        self.assertEqual(SC.select_final([a, b]).value, "b")
        self.assertIsNone(SC.select_final([]))

    def test_allocation_gives_each_family_one_unit_first(self):
        a = SC.Scored("a", "a", [], dispersion=0.9)
        b = SC.Scored("b", "b", [], dispersion=0.1)
        out = [(c.label, n) for c, n in SC.allocate([a, b], 3)]
        self.assertEqual(out, [("a", 2), ("b", 1)])

    def test_allocation_respects_a_zero_budget(self):
        a = SC.Scored("a", "a", [])
        self.assertEqual(SC.allocate([a], 0), [])


class AnswerAdapterTest(unittest.TestCase):
    KEYS = ("REBAR_STEP_CONTROLLER", "REBAR_STEP_CONTROLLER_MODE",
            "REBAR_STEP_CONTROLLER_ANSWER", "REBAR_STEP_CONTROLLER_REPAIR",
            "REBAR_STEP_CONTROLLER_ABSTAIN", "REBAR_VERIFIER",
            "REBAR_STEP_CONTROLLER_RETRY_ANSWER")

    def setUp(self):
        self.saved = env(**{k: None for k in self.KEYS})

    def tearDown(self):
        restore(self.saved)

    def ctx(self, text):
        return {"doc": text, "spans": [(0, len(text), "s")]}

    def test_off_is_identity(self):
        res = ("answer", "99 apples", None)
        self.assertEqual(
            SC.control_answer("How many apples?", self.ctx("I bought 3 apples."),
                              res), res)

    def test_readonly_is_identity_but_traces(self):
        import tempfile
        path = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="readonly")
        res = ("answer", "99 apples", None)
        got = SC.control_answer("How many apples?",
                                self.ctx("I bought 3 apples."), res,
                                trace_path=path)
        self.assertEqual(got, res)
        with open(path) as fh:
            self.assertIn('"mode": "readonly"', fh.read())

    def test_repair_applies_a_forced_difference(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_REPAIR="1")
        text = "The outbound trip took 7 hours and the return trip 4."
        got = SC.control_answer(
            "How many more hours did the outbound trip take than the return?",
            self.ctx(text), ("answer", "7", None))
        self.assertEqual(got[0], "answer")
        self.assertEqual(got[1], "3")

    def test_repair_switch_off_keeps_the_answer(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_REPAIR="0")
        text = "The outbound trip took 7 hours and the return trip 4."
        got = SC.control_answer(
            "How many more hours did the outbound trip take than the return?",
            self.ctx(text), ("answer", "7", None))
        self.assertEqual(got[1], "7")

    def test_abstain_switch_refuses_an_ungrounded_answer(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_ABSTAIN="1")
        got = SC.control_answer("How many apples?", self.ctx("I bought 3 pears."),
                                ("answer", "99 apples", None))
        self.assertEqual(got[0], "abstain")

    def test_abstain_switch_off_keeps_a_refuted_answer(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_ABSTAIN="0")
        got = SC.control_answer("How many apples?", self.ctx("I bought 3 pears."),
                                ("answer", "99 apples", None))
        self.assertEqual(got[0], "answer")

    def test_retry_is_off_by_default(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        calls = []
        res = ("answer", "99 apples", None)
        got = SC.control_answer("How many apples?", self.ctx("3 apples"),
                                res, retry=lambda: calls.append(1) or
                                ("answer", "3", None))
        self.assertEqual(got, res)
        self.assertEqual(calls, [])

    def test_retry_selects_a_verified_different_answer(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        got = SC.control_answer(
            "How many apples?", self.ctx("I bought 3 apples."),
            ("answer", "99 apples", None),
            retry=lambda: ("answer", "3 apples", None))
        self.assertEqual(got[1], "3 apples")

    def test_retry_with_the_same_answer_is_deduped(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        calls = []
        got = SC.control_answer(
            "How many apples?", self.ctx("I bought 3 apples."),
            ("answer", "99 apples", None),
            retry=lambda: calls.append(1) or ("answer", "99 apples", None))
        self.assertEqual(got[1], "99 apples")
        self.assertEqual(len(calls), 1)

    def test_a_refuted_retry_is_not_selected(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        got = SC.control_answer(
            "How many apples?", self.ctx("I bought 3 apples."),
            ("answer", "99 apples", None),
            retry=lambda: ("answer", "77 pears", None))
        self.assertEqual(got[1], "99 apples")

    def test_readonly_spends_no_retry(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="readonly",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        calls = []
        res = ("answer", "99 apples", None)
        got = SC.control_answer("How many apples?", self.ctx("3 apples"),
                                res, retry=lambda: calls.append(1) or
                                ("answer", "3 apples", None))
        self.assertEqual(got, res)
        self.assertEqual(calls, [])

    def test_a_refusal_can_be_replaced_by_a_verified_retry(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        got = SC.control_answer(
            "How many apples?", self.ctx("I bought 3 apples."),
            ("abstain", "no record", None),
            retry=lambda: ("answer", "3 apples", None))
        self.assertEqual(got[0], "answer")
        self.assertEqual(got[1], "3 apples")

    def test_a_refusal_without_retry_is_untouched(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        res = ("abstain", "no record", None)
        self.assertEqual(SC.control_answer("q", self.ctx("x"), res), res)

    def test_readonly_refusal_spends_no_retry(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="readonly",
            REBAR_STEP_CONTROLLER_RETRY_ANSWER="1")
        calls = []
        res = ("abstain", "no record", None)
        got = SC.control_answer("q", self.ctx("x"), res,
                                retry=lambda: calls.append(1) or
                                ("answer", "x", None))
        self.assertEqual(got, res)
        self.assertEqual(calls, [])

    def test_a_non_answer_result_is_untouched(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        res = ("abstain", "no record", None)
        self.assertEqual(SC.control_answer("q", self.ctx("x"), res), res)

    def test_evidence_reads_spans_and_package(self):
        ctx = {"doc": "abcdef", "spans": [(1, 4, "h"), "raw"],
               "_context_package": {"evidence": [{"excerpt": "pkg"}]}}
        self.assertEqual(SC.answer_evidence(ctx), ["bcd", "raw", "pkg"])


class ArgsAdapterTest(unittest.TestCase):
    KEYS = ("REBAR_STEP_CONTROLLER", "REBAR_STEP_CONTROLLER_MODE",
            "REBAR_STEP_CONTROLLER_ARGS")

    def setUp(self):
        self.saved = env(**{k: None for k in self.KEYS})

    def tearDown(self):
        restore(self.saved)

    def test_off_is_identity(self):
        args = {"n": "5"}
        self.assertEqual(BSA.control_args("f", schema({}), args), args)

    def test_numeric_string_is_repaired(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        got = BSA.control_args("f", schema({"n": {"type": "integer"}}),
                               {"n": "5"})
        self.assertEqual(got, {"n": 5})

    def test_clean_call_is_unchanged(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        args = {"n": 5}
        self.assertEqual(BSA.control_args("f", schema(
            {"n": {"type": "integer"}}), args), args)

    def test_veto_drops_an_invalid_call(self):
        env(REBAR_STEP_CONTROLLER="1", REBAR_STEP_CONTROLLER_MODE="on")
        got = BSA.control_args("f", schema({"city": {"type": "string",
                                                     "enum": ["Paris"]}}),
                               {"city": "Berlin"}, veto=True)
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
