from organ.mt_plan_score import PlanWindow


class FakeEnv:
    def __init__(self, *args, **kwargs):
        self.instances = {}
        self.calls = []

    def execute(self, calls):
        self.calls.extend(calls)
        return ["ok" for _ in calls]


def test_head_query_carries_typed_state_plan_window_and_pending():
    import tool_system.bfcl_mt_agent as A

    old_env = A.Env
    A.Env = FakeEnv
    try:
        docs = [{
            "name": "mv", "description": "Move a file.",
            "parameters": {"type": "dict",
                           "properties": {"source": {"type": "string"},
                                          "destination": {"type": "string"}},
                           "required": ["source", "destination"]},
            "_class": "GorillaFileSystem"}]
        agent = A.MultiTurnAgent({"id": "ctx_0", "involved_classes": [
            "GorillaFileSystem"]}, "multi_turn_base", docs)
        method = agent.method("mv")
        agent.state.cwd = "/workspace"
        agent.state.open_files = ["notes.txt"]
        agent.pending = [A.Unresolved("move notes.txt to archive",
                                      "missing:destination", method=method,
                                      args={"source": "notes.txt"})]
        agent.plan_window = PlanWindow()
        agent.plan_window.add_goal("move notes.txt to archive")
        agent.plan_window.record(A.Call("cd", {"folder": "workspace"}),
                                 "ok", "open workspace")
        query = agent._mt_query("move it to archive")
        assert "State: cwd=/workspace" in query
        assert "open_files=notes.txt" in query or "open=notes.txt" in query
        assert "Pending request: move notes.txt to archive" in query
        assert "plan_prefix=" in query
        assert "User: move it to archive" in query
    finally:
        A.Env = old_env
