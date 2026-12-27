import unittest
import os
from unittest import mock
from types import SimpleNamespace

from organ.dialogue_state import DialogueState
from organ.mt_controller import MTController
from organ.mt_schema_world import SchemaWorld
from organ.mt_verifier import ABSTAIN, PASS, REJECT, MTVerifier
from tool_system.bfcl_mt_agent import MultiTurnAgent


def _fn(name, required, desc, read_only=False):
    return {
        "name": name, "description": desc,
        "read_only": read_only,
        "parameters": {
            "type": "object",
            "properties": {p: {"type": "string"} for p in required},
            "required": list(required),
        },
    }


FUNCS = [
    _fn("read_file", ("file_name",), "Read a file", read_only=True),
    _fn("write_file", ("file_name", "content"), "Write a file"),
]


class VerifierTests(unittest.TestCase):
    def test_contract_pass_reject_abstain(self):
        verifier = MTVerifier(SchemaWorld.from_offered(FUNCS),
                              strict_grounding=True)
        state = DialogueState()
        state.observe_user("read notes.txt")
        self.assertEqual(verifier.verify_call(
            "read_file", {"file_name": "notes.txt"}, state,
            "read notes.txt").status, PASS)
        self.assertEqual(verifier.verify_call(
            "read_file", {}, state, "read").status, ABSTAIN)
        self.assertEqual(verifier.verify_call(
            "unknown", {}, state, "x").status, REJECT)
        self.assertEqual(verifier.verify_call(
            "read_file", {"file_name": "hidden.txt"}, state,
            "read notes.txt").status, ABSTAIN)

    def test_mode_and_duplicate_checks(self):
        verifier = MTVerifier(SchemaWorld.from_offered(FUNCS))
        state = DialogueState()
        state.observe_user("turn")
        self.assertEqual(verifier.verify_turn(
            state, "turn", [], "call", FUNCS).status, REJECT)
        self.assertEqual(verifier.verify_turn(
            state, "turn", [], "need_slot", FUNCS).status, REJECT)
        state.record_call("write_file",
                          {"file_name": "x.txt", "content": "hello"},
                          {"ok": True})
        verdict = verifier.verify_turn(
            state, "write x.txt hello",
            [{"write_file": {"file_name": "x.txt",
                             "content": "hello"}}],
            "call", FUNCS)
        self.assertEqual(verdict.status, REJECT)
        self.assertIn("duplicate_write", verdict.issues)


class ControllerTests(unittest.TestCase):
    def test_pass_and_fallback_chain(self):
        ctl = MTController()
        state = DialogueState()
        decision = ctl.plan_turn(
            state, "read notes.txt", FUNCS,
            candidate_calls=[{"read_file": {"file_name": "notes.txt"}}])
        self.assertTrue(decision.verdict.ok)
        self.assertEqual(decision.calls[0][0], "read_file")
        self.assertFalse(decision.used_fallback)

        state2 = DialogueState()
        ctl2 = MTController(fallback=lambda s, t: [
            {"read_file": {"file_name": "notes.txt"}}])
        decision2 = ctl2.plan_turn(
            state2, "read notes.txt", FUNCS,
            candidate_calls=[{"missing_tool": {}}])
        self.assertTrue(decision2.used_fallback)
        self.assertEqual(decision2.calls[0][0], "read_file")
        self.assertTrue(any("verifier_reject" in x["kind"]
                            for x in ctl2.interventions))

    def test_missing_slot_clarify_and_budget(self):
        ctl = MTController()
        state = DialogueState()
        state.observe_user("read it")
        state.set_goal("read it", method="read_file",
                       required=("file_name",))
        state.add_pending("read it", missing=("file_name",),
                          method="read_file")
        decision = ctl.plan_turn(
            state, "read it", FUNCS, candidate_calls=[])
        self.assertEqual(decision.mode, "need_slot")
        self.assertEqual(state.clarify_count, 1)
        self.assertIn("file_name", decision.message)

        state.record_clarify("file_name")
        state.record_clarify("file_name")
        # Budget exhausted: an abstaining candidate is committed instead of
        # asking a third time.
        ctl2 = MTController()
        decision2 = ctl2.plan_turn(
            state, "read mystery.txt", FUNCS,
            candidate_calls=[{"read_file":
                              {"file_name": "mystery.txt"}}])
        self.assertFalse(decision2.forced)
        state.set_goal("read it", method="read_file",
                       required=("file_name",))
        state.add_pending("read it", missing=("file_name",))
        decision3 = ctl2.plan_turn(
            state, "read it", FUNCS,
            candidate_calls=[{"read_file": {"file_name": "x.txt"}}])
        self.assertTrue(decision3.forced or decision3.mode != "need_slot")

    def test_execute_chain_updates_state_and_stops_on_error(self):
        ctl = MTController()
        state = DialogueState()
        calls = iter([[{"read_file": {"file_name": "a.txt"}}],
                      [{"read_file": {"file_name": "b.txt"}}]])
        provider = lambda s, step: next(calls, None)
        executed = ctl.execute_chain(
            state, "read a.txt b.txt", FUNCS, provider,
            lambda call: {"ok": True}, max_steps=2)
        self.assertEqual(len(executed), 2)
        self.assertEqual(len(state.tool_history), 2)

        state2 = DialogueState()
        executed2 = ctl.execute_chain(
            state2, "read bad.txt", FUNCS,
            lambda s, step: ([{"read_file": {"file_name": "bad.txt"}}]
                             if step == 0 else None),
            lambda call: "Error: not found", max_steps=2)
        self.assertEqual(len(executed2), 1)
        self.assertTrue(any("execution_error" in x["kind"]
                            for x in ctl.interventions))

    def test_agent_flag_hook_drops_rejected_calls(self):
        class Dummy:
            pass
        agent = Dummy()
        agent._mt_schema_fallback = MultiTurnAgent._mt_schema_fallback.__get__(
            agent, Dummy)
        agent._mt_repair_calls = MultiTurnAgent._mt_repair_calls.__get__(
            agent, Dummy)
        agent._mt_bind_state_refs = \
            MultiTurnAgent._mt_bind_state_refs.__get__(agent, Dummy)
        agent.dialogue_state = DialogueState()
        agent.catalogue = {f["name"]: f for f in FUNCS}
        agent.dialogue_state.observe_user("read notes.txt")
        good = SimpleNamespace(name="read_file",
                               args={"file_name": "notes.txt"})
        out = MultiTurnAgent._mt_controller_filter(
            agent, "read notes.txt", [good])
        self.assertEqual(out[0].name, good.name)
        self.assertEqual(out[0].args, good.args)
        bad = SimpleNamespace(name="not_offered", args={})
        out_bad = MultiTurnAgent._mt_controller_filter(
            agent, "read notes.txt", [bad])
        # Default mode keeps a terminal legacy safety net so the flag cannot
        # turn an executable turn into an empty one; the verifier still logs.
        self.assertEqual(out_bad, [bad])
        self.assertTrue(any("verifier_reject" in x
                            for x in agent.controller_interventions))

        with mock.patch.dict(
                os.environ, {"REBAR_MT_CONTROLLER_FALLBACK": "1"}):
            fallback_agent = Dummy()
            fallback_agent._mt_schema_fallback = \
                MultiTurnAgent._mt_schema_fallback.__get__(
                    fallback_agent, Dummy)
            fallback_agent._mt_repair_calls = \
                MultiTurnAgent._mt_repair_calls.__get__(
                    fallback_agent, Dummy)
            fallback_agent._mt_bind_state_refs = \
                MultiTurnAgent._mt_bind_state_refs.__get__(
                    fallback_agent, Dummy)
            fallback_agent.dialogue_state = DialogueState()
            fallback_agent.catalogue = {f["name"]: f for f in FUNCS}
            fallback_agent.dialogue_state.observe_user(
                "read_file 'notes.txt'")
            out_fb = MultiTurnAgent._mt_controller_filter(
                fallback_agent, "read_file 'notes.txt'", [bad])
            self.assertEqual(out_fb[0].name, "read_file")
            self.assertEqual(out_fb[0].args["file_name"], "notes.txt")

    def test_generic_state_binding_and_empty_content_fallback(self):
        class Dummy:
            pass
        agent = Dummy()
        agent._mt_bind_state_refs = \
            MultiTurnAgent._mt_bind_state_refs.__get__(agent, Dummy)
        agent._mt_empty_turn_calls = \
            MultiTurnAgent._mt_empty_turn_calls.__get__(agent, Dummy)
        agent.catalogue = {
            "cat": {"name": "cat", "description": "file tool",
                    "parameters": {"type": "object", "properties": {
                        "file_name": {"type": "string"}},
                        "required": ["file_name"]}},
            "cd": {"name": "cd", "description": "file tool",
                   "parameters": {"type": "object", "properties": {
                       "folder": {"type": "string"}},
                       "required": ["folder"]}},
            "create_ticket": {
                "name": "create_ticket", "description": "Create a ticket",
                "parameters": {"type": "object", "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {"type": "integer"}},
                    "required": ["title", "description", "priority"]}},
        }
        agent.dialogue_state = DialogueState()
        agent.dialogue_state.observe_user("Create ticket")
        agent.dialogue_state.record_call(
            "create_ticket",
            {"title": "emergency", "description": "old", "priority": 3},
            {"ticket_id": 1})
        agent.dialogue_state.observe_user("same title")
        call = SimpleNamespace(name="create_ticket", args={
            "title": "old", "description": "old", "priority": 3})
        bound = MultiTurnAgent._mt_bind_state_refs(
            agent, [call], "same title")
        self.assertEqual(bound[0].args["title"], "emergency")

        agent.dialogue_state.observe_user("find")
        agent.dialogue_state.record_call(
            "find", {}, {"matches": ["./Documents/annual_report.txt"]})
        agent.dialogue_state.observe_user("What's inside?")
        calls = MultiTurnAgent._mt_empty_turn_calls(
            agent, "What's inside?")
        self.assertEqual([c.name for c in calls], ["cd", "cat"])
        self.assertEqual(calls[0].args["folder"], "Documents")
        self.assertEqual(calls[1].args["file_name"], "annual_report.txt")


if __name__ == "__main__":
    unittest.main()
