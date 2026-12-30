"""A standing job asked through the engine must not re-enter the schedule turn that asked it."""
import threading

from tool_system import api_graph_schedule as api


class ReentrantCtl:
    """The engine: its turn runs the sentence back through the schedule turn, as the chat pipeline does."""

    def __init__(self):
        self.calls = []
        self.jobs = []
        self._pending = None

    def _load(self, tool):
        return list(self.jobs) if tool == "jobs" else []

    def do_create(self, tool, fields):
        raise AssertionError("no meeting is created here")

    def turn(self, text, **kw):
        if text == "confirm":
            self.calls.append(("confirm", self._pending))
            self.jobs.append({"id": "j1", "sentence": self._pending})
            return {"status": "done", "id": "j1"}
        self.calls.append(("turn", text))
        self._pending = text
        api.handle(text, self, "reentry", False)
        return {"status": "pending_confirm", "note": "Reply confirm to activate."}


def test_standing_job_request_terminates(monkeypatch):
    monkeypatch.setenv("REBAR_TZ", "Europe/Madrid")
    api._USERS.clear()
    ctl = ReentrantCtl()
    outcome = {}

    def run():
        try:
            api.handle("remind me to stretch at 3pm", ctl, "reentry", False)
            outcome["reply"] = api.handle("yes", ctl, "reentry", False)
        except BaseException as exc:  # recursion or lock errors are the fault too
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(20)
    assert not worker.is_alive(), "schedule turn never returned: it re-entered itself"
    assert "error" not in outcome, repr(outcome.get("error"))
    assert outcome["reply"] is not None
    assert [c[0] for c in ctl.calls].count("turn") <= 2
