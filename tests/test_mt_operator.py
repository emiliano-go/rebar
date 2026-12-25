from dataclasses import dataclass

from organ.mt_operator import plan_turn


@dataclass
class Call:
    name: str
    args: dict

    def render(self):
        return self.name + "(" + ",".join(f"{k}={v}" for k, v in self.args.items()) + ")"


class FakeAgent:
    def __init__(self):
        self.files = {"a.txt": "root"}
        self.dirs = {"new"}
        self.cwd = "."
        self.auth = False

    def replay(self, calls):
        files = dict(self.files)
        dirs = set(self.dirs)
        cwd = self.cwd
        auth = self.auth
        results = []
        for call in calls:
            name = call.name
            if name == "cd":
                target = call.args.get("folder")
                if target not in dirs and target != ".":
                    results.append("Error: no directory %s" % target)
                    continue
                cwd = target if target != "." else "."
                results.append("ok")
            elif name == "ls":
                results.append(sorted(files))
            elif name == "mkdir":
                dirs.add(call.args.get("dir_name"))
                results.append("ok")
            elif name == "cat":
                fname = call.args.get("file_name")
                if cwd != "docs" or fname not in files:
                    results.append("Error: file not found")
                else:
                    results.append(files[fname])
            elif name in ("mv", "cp"):
                src = call.args.get("source")
                dest = call.args.get("destination")
                if src not in files or dest not in dirs:
                    results.append("Error: cannot transfer")
                    continue
                if name == "mv":
                    files.pop(src)
                files[dest + "/" + src] = "moved"
                results.append("ok")
            elif name == "authenticate":
                auth = True
                results.append("ok")
            elif name == "post":
                if not auth:
                    results.append("Error: not authenticated")
                else:
                    results.append("posted")
            else:
                results.append("ok")
        return results, (tuple(sorted(files)), tuple(sorted(dirs)), cwd, auth)


def test_auth_precondition_is_ordered_before_core():
    agent = FakeAgent()
    calls = [Call("authenticate", {"u": "x"}), Call("post", {"text": "hi"})]
    plan = plan_turn(agent, [("post this", calls)])
    assert plan is not None
    assert [c.call.name for c in plan.operators] == ["authenticate", "post"]


def test_navigation_helper_is_kept_when_core_needs_it():
    agent = FakeAgent()
    agent.dirs.add("docs")
    calls = [Call("cd", {"folder": "docs"}), Call("cat", {"file_name": "a.txt"})]
    plan = plan_turn(agent, [("read a.txt", calls)])
    assert plan is not None
    assert [c.call.name for c in plan.operators] == ["cd", "cat"]


def test_clean_original_plan_is_preserved():
    agent = FakeAgent()
    calls = [Call("ls", {}), Call("authenticate", {"u": "x"}),
             Call("post", {"text": "hi"})]
    plan = plan_turn(agent, [("post this", calls)])
    assert plan is not None
    assert plan.reason == "original_replay_clean"
    assert [c.call.name for c in plan.operators] == ["ls", "authenticate", "post"]


def test_invalid_order_is_repaired_by_search():
    agent = FakeAgent()
    agent.auth = False
    calls = [Call("post", {"text": "hi"}),
             Call("authenticate", {"u": "x"})]
    plan = plan_turn(agent, [("post this", calls)])
    assert plan is not None
    assert plan.reason == "shortest_replay_clean"
    assert [c.call.name for c in plan.operators] == ["authenticate", "post"]


def test_create_directory_helper_enables_transfer():
    agent = FakeAgent()
    calls = [Call("mkdir", {"dir_name": "new"}),
             Call("mv", {"source": "a.txt", "destination": "new"})]
    agent.dirs = set()
    plan = plan_turn(agent, [("move a.txt into new", calls)])
    assert plan is not None
    assert [c.call.name for c in plan.operators] == ["mkdir", "mv"]


def test_multiple_cores_keep_clause_order_and_helpers():
    agent = FakeAgent()
    items = [
        ("post this", [Call("authenticate", {"u": "x"}),
                       Call("post", {"text": "hi"})]),
        ("add dir", [Call("mkdir", {"dir_name": "notes"})]),
    ]
    plan = plan_turn(agent, items)
    assert plan is not None
    names = [c.call.name for c in plan.operators]
    assert names[0] == "authenticate"
    assert names[1] == "post"
    assert names[-1] == "mkdir"


def test_no_plan_when_core_can_never_run():
    agent = FakeAgent()
    calls = [Call("cat", {"file_name": "missing.txt"})]
    assert plan_turn(agent, [("read missing", calls)]) is None
