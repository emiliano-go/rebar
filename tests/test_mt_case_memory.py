from dataclasses import dataclass
from types import SimpleNamespace

from organ.mt_case_memory import CaseMemory


@dataclass
class Call:
    name: str
    args: dict

    def render(self):
        return self.name + "(" + ",".join(
            f"{k}={v}" for k, v in self.args.items()) + ")"


class Agent:
    def __init__(self):
        self.state = SimpleNamespace(open_files=[], cwd="")
        self.catalogue = {"send": SimpleNamespace(
            name="send", properties={"to": {}, "body": {}},
            required=("to", "body"))}

    def method(self, name):
        return self.catalogue.get(name)

    def replay(self, calls):
        return ["ok" for _ in calls], None


def test_case_reuse_adapts_arguments_from_the_current_clause():
    memory = CaseMemory()
    old = [Call("send", {"to": "alice", "body": "hello"})]
    assert memory.record("send a message to alice", old)
    assert memory.propose(Agent(), "send a message to alice",
                          methods=["send"]) is not None
    # A different literal that the old case does not contain is rejected
    # rather than replaying a stale binding.
    assert memory.propose(Agent(), "send a message to bob",
                          methods=["send"]) is None


def test_case_memory_is_session_local_and_bounded():
    memory = CaseMemory(limit=2)
    for key in ("one", "two", "three"):
        memory.record(key, [Call("send", {"to": key, "body": "hi"})])
    assert len(memory.cases) == 2
    assert CaseMemory().cases == []
