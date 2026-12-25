from dataclasses import dataclass
from types import SimpleNamespace

from organ.mt_goal import (
    _main_request_clause, effect_coverage, plan_clause, prune_helpers,
    protected_indices)
from organ.mt_plan_score import PlanWindow, PlanWindowScorer


@dataclass
class Call:
    name: str
    args: dict

    def render(self):
        return self.name + "(" + ",".join(
            f"{k}={v}" for k, v in self.args.items()) + ")"


@dataclass
class Method:
    name: str
    required: tuple = ()
    class_name: str = ""


class FakeAgent:
    def __init__(self):
        self.state = SimpleNamespace(open_files=[], cwd="")
        self.catalogue = {
            "cd": Method("cd", ("folder",)),
            "cp": Method("cp", ("source", "destination")),
            "mv": Method("mv", ("source", "destination")),
            "auth": Method("auth", ()),
            "post": Method("post", ()),
            "mkdir": Method("mkdir", ("dir_name",)),
        }
        self.files = {"a.txt": "root", "b.txt": "root"}
        self.dirs = {"workspace", "dest"}
        self.cwd = "."
        self.auth = False

    def method(self, name):
        return self.catalogue.get(name)

    def _intent_method(self, clause):
        return None

    def _preconditions(self, method):
        if method is not None and method.name == "post" and not self.auth:
            return [Call("auth", {})]
        return []

    def _repair(self, call, result):
        return []

    def replay(self, calls):
        files = dict(self.files)
        dirs = set(self.dirs)
        cwd = self.cwd
        auth = self.auth
        results = []
        for call in calls:
            name = call.name
            if name == "cd":
                if call.args.get("folder") not in dirs:
                    results.append("Error: no directory")
                    continue
                cwd = call.args["folder"]
                results.append("ok")
            elif name == "auth":
                auth = True
                results.append("ok")
            elif name == "post":
                results.append("posted" if auth else "Error: not authenticated")
            elif name in ("cp", "mv"):
                src = call.args.get("source")
                dest = call.args.get("destination")
                if src not in files or dest not in dirs:
                    results.append("Error: cannot transfer")
                    continue
                if name == "mv":
                    files.pop(src)
                files[dest + "/" + src] = "moved"
                results.append("ok")
            elif name == "mkdir":
                dirs.add(call.args.get("dir_name"))
                results.append("ok")
            else:
                results.append("ok")
        return results, (tuple(sorted(files)), tuple(sorted(dirs)), cwd, auth)

    def _state_digest(self, instances):
        return None


def test_prune_drops_stale_helper_but_keeps_grounded_navigation():
    agent = FakeAgent()
    calls = [Call("cd", {"folder": "workspace"}),
             Call("cp", {"source": "a.txt", "destination": "workspace"}),
             Call("mv", {"source": "a.txt", "destination": "dest"})]
    # The copy is not a requested operation and is not needed for the move.
    pruned, dropped = prune_helpers(agent, "rename a.txt in workspace to dest", calls)
    assert [c.name for c in pruned] == ["cd", "mv"]
    assert [c.name for c in dropped] == ["cp"]
    # Navigation whose folder the request names stays protected.
    keep = protected_indices(agent, "do the rename in workspace", calls)
    assert 0 in keep


def test_effect_coverage_replays_and_requires_a_delta():
    agent = FakeAgent()
    ok, detail = effect_coverage(
        agent, "create dir", [Call("mkdir", {"dir_name": "new"})])
    assert ok and detail["state_delta"]
    ok, detail = effect_coverage(
        agent, "create dir", [Call("mkdir", {"dir_name": "dest"})])
    assert not ok and detail["reason"] == "no_state_delta"


def test_plan_clause_prefers_pruned_goal_covering_candidate():
    agent = FakeAgent()
    calls = [Call("auth", {}), Call("cp", {
        "source": "a.txt", "destination": "dest"}), Call("post", {})]
    goal = plan_clause(agent, "post the update", calls,
                       window=PlanWindow(), scorer=PlanWindowScorer())
    assert goal.calls
    assert [c.name for c in goal.calls] == ["auth", "post"]


def test_solution_has_no_protected_helper_loss_and_plan_window_tracks():
    agent = FakeAgent()
    window = PlanWindow()
    window.add_goal("post the update")
    window.record(Call("auth", {}), "ok", "post the update")
    assert any("plan_prefix=" in line for line in window.lines())


def test_pending_filter_drops_unactionable_fragments():
    import tool_system.bfcl_mt_agent as A
    missing = A.Unresolved("send an email to bob", "missing:recipient,body",
                           method=Method("send_email", ("recipient", "body")))
    assert missing.carryable()
    fragment = A.Unresolved("shift it over to the folder", "no_destination",
                            method=Method("mv", ("source", "destination")))
    assert not fragment.carryable()
    chatter = A.Unresolved("thanks", "no_method")
    assert not chatter.carryable()
    truncated = A.Unresolved("I need to do a review as my", "no_files",
                             method=Method("diff", ("file_name1", "file_name2")))
    assert not truncated.carryable()
    direct = A.Unresolved(
        "I could really use your help to get those doors unlocked", "no_method")
    assert direct.carryable()


def test_subordinate_context_is_not_a_synthesized_goal():
    assert _main_request_clause(
        "After the file transfer, display 'summary.txt'") ==         "display 'summary.txt'"
