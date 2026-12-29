"""A refused web judgement says what it was shown and why, in the step the turn graph keeps."""
from organ import web_find, web_loop


def test_judge_step_keeps_what_was_shown_and_why(monkeypatch):
    page = web_find.Passage(text="Gold has the chemical symbol Au.", title="Gold", url="https://x.org/gold", date=None)

    def search(self, queries, reason):
        return reason == "question"

    def top(self):
        self.rank_seconds = 0.0
        return [page]

    monkeypatch.setattr(web_loop._Run, "search", search)
    monkeypatch.setattr(web_loop._Run, "read", lambda self, reason, limit: False)
    monkeypatch.setattr(web_loop._Run, "top", top)
    monkeypatch.setattr(web_loop._Run, "missing", lambda self: [])
    why = {"stage": "selection", "decision": "passage_unanswerable"}
    got = web_loop.run("What is the chemical symbol for gold?",
                       judge=lambda q, p: {"status": "abstain", "why": why})
    step = next(s for s in got.steps if s["step"] == "judge")
    assert got.answer is None
    assert step["outcome"] == "refused"
    assert step["why"] == why
    assert step["shown"] == [{"text": page.text, "source": "Gold", "url": page.url}]
