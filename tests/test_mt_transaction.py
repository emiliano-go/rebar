from types import SimpleNamespace

from organ.mt_transaction import choose_plan, redundant_variants


class FakeAgent:
    def __init__(self):
        self.methods = {
            "find": SimpleNamespace(name="find", required=(),
                                    properties={"path": {}, "name": {}}),
            "cd": SimpleNamespace(name="cd", required=(),
                                  properties={"folder": {}}),
        }
        self.calls = 0

    def method(self, name):
        return self.methods.get(name)

    def replay(self, calls):
        self.calls += 1
        results = []
        for call in calls:
            if call.name not in self.methods:
                results.append("Error: no instance")
            else:
                results.append("ok")
        return results, tuple(c.name for c in calls)


class Call:
    def __init__(self, name, args):
        self.name = name
        self.args = args

    def render(self):
        return "%s(%r)" % (self.name, sorted(self.args.items()))


def test_redundant_zero_arg_duplicate_is_removed():
    calls = [Call("find", {"path": ".", "name": "test"}),
             Call("find", {})]
    variants = redundant_variants(calls)
    assert len(variants) == 2
    assert len(variants[1]) == 1
    assert variants[1][0].args == {"path": ".", "name": "test"}


def test_choose_plan_prefers_replay_clean_trimmed_plan():
    agent = FakeAgent()
    calls = [Call("find", {"path": ".", "name": "test"}),
             Call("find", {})]
    chosen, result = choose_plan(agent, calls, "find test files")
    assert len(chosen) == 1
    assert result is not None and result.replay_ok


def test_replay_error_rejected_and_original_kept():
    agent = FakeAgent()
    bad = [Call("cd", {"folder": "x"}), Call("missing", {})]
    chosen, result = choose_plan(agent, bad, "go there")
    assert [c.name for c in chosen] == ["cd", "missing"]
    assert result is None
