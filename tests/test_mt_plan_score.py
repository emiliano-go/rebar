from dataclasses import dataclass
from types import SimpleNamespace

from organ.mt_plan_score import PlanWindow, PlanWindowScorer


@dataclass
class Call:
    name: str
    args: dict

    def render(self):
        return self.name + "(" + ",".join(
            f"{k}={v}" for k, v in self.args.items()) + ")"


class Agent:
    def __init__(self):
        self.state = SimpleNamespace(open_files=["a.txt"], cwd="")
        self.catalogue = {"ls": SimpleNamespace(name="ls"),
                          "mv": SimpleNamespace(name="mv")}

    def method(self, name):
        return self.catalogue.get(name)

    def replay(self, calls):
        results = ["Error: rejected" if getattr(c, "name", "") == "post"
                   else "ok" for c in calls]
        return results, tuple(
            (getattr(c, "name", ""), tuple(sorted(c.args.items())))
            for c in calls)


def test_scorer_chooses_valid_goal_plan_and_updates():
    agent = Agent()
    window = PlanWindow()
    window.record(Call("ls", {}), "ok")
    scorer = PlanWindowScorer()
    winner = Call("mv", {"source": "a.txt", "destination": "b.txt"})
    redundant = Call("ls", {})
    picked = scorer.choose(agent, "rename a.txt to b.txt", [
        ("valid", [winner], [winner], False),
        ("redundant", [redundant], [redundant], False),
    ], window=window)
    assert picked is not None
    assert picked[0] == "valid"
    # valid but replay-error candidate can never win
    bad = scorer.choose(agent, "post", [("bad", [Call("post", {})],
                                       [Call("post", {})], False)])
    assert bad is None
