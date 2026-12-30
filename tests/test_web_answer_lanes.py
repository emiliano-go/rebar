"""Regression tests for the general-question answer lanes (plan-general 1, 2, 7).

Inputs are synthetic and written from the behaviour, not copied from the
user's result file.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "organ"), os.path.join(ROOT, "core_py")):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ import explain_web  # noqa: E402
from core_py import explain_route  # noqa: E402
import core_py.shared  # noqa: E402,F401
import core_py.handle_gates as hg  # noqa: E402


class _Ctl:
    def __init__(self, level="external", auto_web=False):
        self._level = level
        self._auto_web = auto_web

    def _surface(self, name):
        return {"level": self._level}


class ExplainQueryTest(unittest.TestCase):
    def test_frames_are_removed_from_the_subject(self):
        self.assertEqual(explain_web._concept_query(
            "Explain photosynthesis in simple words"), "photosynthesis")
        self.assertEqual(explain_web._concept_query(
            "explain the Krebs cycle, please"), "Krebs cycle")
        self.assertEqual(explain_web._concept_query(
            "What is an index fund?"), "index fund")

    def test_like_im_ten_frame_is_removed(self):
        q = explain_web._concept_query("Can you explain photosynthesis like I'm ten?")
        self.assertEqual(q, "photosynthesis")

    def test_pronoun_only_query_has_no_subject(self):
        q = explain_web._concept_query("Can you explain it like I'm ten?")
        self.assertFalse(explain_web._has_subject(q))
        self.assertTrue(explain_web._has_subject("photosynthesis"))

    def test_concept_card_refuses_without_search_when_no_subject(self):
        calls = []
        orig = explain_web._web_rows
        explain_web._web_rows = lambda *a, **k: (calls.append(a) or ([], "x"))
        try:
            card = explain_web._concept_card("Explain it")
        finally:
            explain_web._web_rows = orig
        self.assertTrue(card.abstained)
        self.assertEqual(calls, [])


class ExplainConsentTest(unittest.TestCase):
    def test_explain_has_no_door_of_its_own(self):
        """Only the web move goes outside; it asks `web_allowed` first and what it finds is judged."""
        import inspect
        self.assertFalse(hasattr(explain_route, "_web_consented"))
        self.assertIn("web=False", inspect.getsource(explain_route._card_result))

    def test_the_web_move_asks_before_it_looks(self):
        from types import SimpleNamespace
        from tool_system.loop_moves import web
        looked = []
        for allowed in (False, True):
            ctl = SimpleNamespace(web_allowed=lambda *_a, _ok=allowed, **_k: _ok,
                                  web_look=lambda *a: looked.append(a) or {"status": "abstain", "reason": "none"})
            state = SimpleNamespace(attempt=1, misses=[("x", SimpleNamespace(data={}))], wanted={}, part=0, place="", kind="lookup",
                                    own_file=set(), graph=SimpleNamespace(rejected=lambda _p: False))
            web.moves(SimpleNamespace(ctl=ctl, plain=True))["web"].run("explain how a kiln holds its heat?", state)
            self.assertEqual(bool(looked), allowed)

    def test_explain_default_is_no_web(self):
        import inspect
        from organ import explain
        self.assertFalse(inspect.signature(explain.answer)
                         .parameters["web"].default)

    def test_no_web_call_when_consent_is_off(self):
        from organ import explain
        calls = []
        orig = explain_web._web_rows
        explain_web._web_rows = lambda *a, **k: (calls.append(a) or ([], "x"))
        try:
            card = explain.answer("Explain what an index fund is",
                                  workspace_root=ROOT, web=False)
        finally:
            explain_web._web_rows = orig
        self.assertEqual(calls, [])
        self.assertTrue(card.abstained)


class DocsFirstAnswerTest(unittest.TestCase):
    def test_conflict_is_not_an_answer(self):
        class C:
            docs = {"x": 1}

            def _docs_answer(self, text):
                return {"status": "conflict", "value": "answers don't agree",
                        "source": "bash.md"}

            def route(self, text):
                return "docs"
        self.assertIsNone(hg._docs_first_open_answer(C(), "What is the capital of Japan?"))

    def test_unrelated_manual_does_not_answer(self):
        ans = {"status": "done", "value": "The shell reads its startup files.",
               "source": "bash.md"}
        self.assertFalse(hg._docs_answer_relevant(
            "What is the capital of Japan?", ans))

    def test_matching_document_still_answers(self):
        ans = {"status": "done", "value": "Japan's capital is Tokyo.",
               "source": "geo.md"}
        self.assertTrue(hg._docs_answer_relevant(
            "What is the capital of Japan?", ans))


if __name__ == "__main__":
    unittest.main()
