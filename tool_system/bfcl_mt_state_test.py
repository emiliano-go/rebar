"""Gates for the multi-turn agent's carried state and empty-turn recovery.

The official mock APIs need bfcl_eval, so this file drives the agent over a
small in-process file system that speaks the same method surface
(cd/ls/mv/cp/sort/diff/...).  What is pinned here is the behaviour the typed
TurnState exists for:

- state is carried from one turn into the next (cwd, open files, last result,
  missing parameters, pending method),
- a turn with no lexical method match continues the last action from state,
- a grammar/schema fallback can be wired without the agent depending on it,
- an otherwise empty turn still runs a pending action the state completes,
- filesystem plans resolve two-file diffs from state, never repeat a move,
  and keep the operator's order.

    python tool_system/bfcl_mt_state_test.py

The end-to-end official measurement is a separate run and needs both
``bfcl_eval`` 2025.6.11 and ``mpmath`` importable, for example::

    PYTHONPATH=<site-packages with mpmath>:<bfcl_eval wheel>:tool_system \
        python tool_system/bfcl_official.py

Without mpmath the MathAPI mock cannot import and 25 episodes per category
are reported as adapter errors instead of being measured.
"""
import ast
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import bfcl_mt_agent as A  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:240]))
    if not ok:
        fails += 1


# -- a tiny file system ------------------------------------------------------
class _Node:
    def __init__(self, name, parent=None):
        self.name = name
        self.parent = parent
        self.contents = {}


class Directory(_Node):
    pass


class File(_Node):
    def __init__(self, name, parent=None, content=""):
        super().__init__(name, parent)
        self.content = content


def make_tree(spec):
    root = Directory("root")

    def build(node, items):
        for name, value in items.items():
            if isinstance(value, dict):
                child = Directory(name, node)
                node.contents[name] = child
                build(child, value)
            else:
                node.contents[name] = File(name, node, str(value))

    build(root, spec)
    return root


class FakeGorilla:
    """The GorillaFileSystem method surface over an in-memory tree."""

    def __init__(self, spec):
        self.root = make_tree(spec)
        self._current_dir = self.root

    # -- tree helpers ----------------------------------------------------
    def _path(self, node=None):
        node = node if node is not None else self._current_dir
        parts = []
        while node is not None and node is not self.root:
            parts.append(node.name)
            node = node.parent
        return tuple(reversed(parts))

    def _item(self, name):
        return self._current_dir.contents.get(name)

    def _file(self, name):
        item = self._item(name)
        return item if isinstance(item, File) else None

    def _dir(self, name):
        item = self._item(name)
        return item if isinstance(item, Directory) else None

    def _clone(self, node, parent, name=None):
        if isinstance(node, Directory):
            new = Directory(name or node.name, parent)
            for child_name, child in node.contents.items():
                new.contents[child_name] = self._clone(child, new)
            return new
        return File(name or node.name, parent, node.content)

    # -- mock API --------------------------------------------------------
    def cd(self, folder):
        if folder == "..":
            if self._current_dir.parent is None:
                return "Already at root"
            self._current_dir = self._current_dir.parent
            return "Changed to parent"
        item = self._dir(folder)
        if item is None:
            return "Error: directory not found"
        self._current_dir = item
        return "Changed to %s" % folder

    def pwd(self):
        return "/" + "/".join(self._path())

    def ls(self, a=False):
        names = list(self._current_dir.contents)
        if not a:
            names = [name for name in names if not name.startswith(".")]
        return {"current_directory_content": names}

    def mkdir(self, dir_name):
        if dir_name in self._current_dir.contents:
            return "Error: directory already exists"
        self._current_dir.contents[dir_name] = Directory(
            dir_name, self._current_dir)
        return "Created %s" % dir_name

    def touch(self, file_name):
        if file_name not in self._current_dir.contents:
            self._current_dir.contents[file_name] = File(
                file_name, self._current_dir)
        return "Touched %s" % file_name

    def echo(self, content, file_name=None):
        if file_name is None:
            return content
        target = self._file(file_name)
        if target is None:
            return "Error: file not found"
        target.content = (target.content + "\n" if target.content else "") \
            + str(content)
        return target.content

    def cat(self, file_name):
        target = self._file(file_name)
        return target.content if target else "Error: file not found"

    def sort(self, file_name):
        target = self._file(file_name)
        if target is None:
            return "Error: file not found"
        return "\n".join(sorted(target.content.splitlines()))

    def diff(self, file_name1, file_name2):
        first, second = self._file(file_name1), self._file(file_name2)
        if first is None or second is None:
            return "Error: file not found"
        left, right = first.content.splitlines(), second.content.splitlines()
        out = ["- " + line for line in left if line not in right]
        out += ["+ " + line for line in right if line not in left]
        return "\n".join(out) or "no differences"

    def grep(self, file_name, pattern):
        target = self._file(file_name)
        if target is None:
            return "Error: file not found"
        hits = [line for line in target.content.splitlines()
                if pattern in line]
        return "\n".join(hits) if hits else "No matches"

    def find(self, name=None, path="."):
        found = []

        def walk(node, prefix):
            for item_name, item in node.contents.items():
                here = prefix + (item_name,)
                if name is None or item_name == name:
                    found.append("/".join(here))
                if isinstance(item, Directory):
                    walk(item, here)

        walk(self._current_dir, ())
        return found or "Nothing found"

    def mv(self, source, destination):
        item = self._item(source)
        if item is None:
            return "Error: source not found"
        target = self._dir(destination)
        if target is not None:
            if source in target.contents:
                return "Error: destination has an item with that name"
            del self._current_dir.contents[source]
            target.contents[source] = item
            item.parent = target
            return "Moved %s" % source
        if destination in self._current_dir.contents:
            return "Error: destination exists"
        del self._current_dir.contents[source]
        item.name = destination
        self._current_dir.contents[destination] = item
        return "Renamed %s" % source

    def cp(self, source, destination):
        item = self._item(source)
        if item is None:
            return "Error: source not found"
        target = self._dir(destination)
        if target is not None:
            if source in target.contents:
                return "Error: destination has an item with that name"
            target.contents[source] = self._clone(item, target)
            return "Copied %s" % source
        self._current_dir.contents[destination] = self._clone(
            item, self._current_dir, destination)
        return "Copied to %s" % destination

    def rm(self, file_name):
        if file_name not in self._current_dir.contents:
            return "Error: file not found"
        del self._current_dir.contents[file_name]
        return "Removed %s" % file_name

    def rmdir(self, dir_name):
        target = self._dir(dir_name)
        if target is None:
            return "Error: directory not found"
        del self._current_dir.contents[dir_name]
        return "Removed %s" % dir_name

    def wc(self, file_name, mode="l"):
        target = self._file(file_name)
        if target is None:
            return "Error: file not found"
        if mode == "w":
            return len(target.content.split())
        if mode == "c":
            return len(target.content)
        return len(target.content.splitlines())

    def tail(self, file_name, lines=10):
        target = self._file(file_name)
        if target is None:
            return "Error: file not found"
        return "\n".join(target.content.splitlines()[-int(lines):])


class FakeEnv:
    """The agent's environment, backed by one fake mock API instance."""

    current = {}

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.instances = dict(FakeEnv.current)

    def execute(self, calls):
        out = []
        for text in calls:
            self.calls.append(text)
            out.append(self._run(text))
        return out

    def _run(self, text):
        try:
            node = ast.parse(text, mode="eval").body
            name = (node.func.attr if isinstance(node.func, ast.Attribute)
                    else node.func.id)
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
        except (SyntaxError, ValueError):
            return "Error: unreadable call"
        for inst in self.instances.values():
            fn = getattr(inst, name, None)
            if fn is None:
                continue
            try:
                return fn(**args)
            except Exception as exc:  # the real executor reports, never raises
                return "Error during execution: %s" % exc
        return "ok"


class BankStub:
    def get_account_info(self):
        return {"account_id": "ACC1", "balance": 100}


def fs_docs():
    """Catalogue entries for the methods these gates use."""
    specs = {
        "cd": ({"folder": "string"}, ["folder"],
               "Change the current working directory."),
        "pwd": ({}, [], "Print the current working directory."),
        "ls": ({"a": "boolean"}, [], "List the contents of a directory."),
        "mkdir": ({"dir_name": "string"}, ["dir_name"],
                  "Create a new directory."),
        "touch": ({"file_name": "string"}, ["file_name"],
                  "Create a new file."),
        "echo": ({"content": "string", "file_name": "string"}, ["content"],
                 "Write content into a file."),
        "cat": ({"file_name": "string"}, ["file_name"],
                "Display the contents of a file."),
        "sort": ({"file_name": "string"}, ["file_name"],
                 "Sort the lines of a file."),
        "diff": ({"file_name1": "string", "file_name2": "string"},
                 ["file_name1", "file_name2"],
                 "Compare two files line by line."),
        "grep": ({"file_name": "string", "pattern": "string"},
                 ["file_name", "pattern"],
                 "Search a file for lines matching a pattern."),
        "find": ({"name": "string", "path": "string"}, [],
                 "Find files by name."),
        "mv": ({"source": "string", "destination": "string"},
               ["source", "destination"], "Move or rename a file."),
        "cp": ({"source": "string", "destination": "string"},
               ["source", "destination"], "Copy a file."),
        "rm": ({"file_name": "string"}, ["file_name"], "Delete a file."),
        "rmdir": ({"dir_name": "string"}, ["dir_name"],
                  "Delete a directory."),
        "wc": ({"file_name": "string", "mode": "string"}, ["file_name"],
               "Count lines, words or characters in a file."),
        "tail": ({"file_name": "string", "lines": "integer"}, ["file_name"],
                 "Show the last lines of a file."),
    }
    docs = []
    for name, (props, required, description) in specs.items():
        docs.append({
            "name": name, "description": description,
            "parameters": {"type": "dict",
                           "properties": {key: {"type": kind,
                                                "description": key}
                                          for key, kind in props.items()},
                           "required": required},
            "_class": "GorillaFileSystem"})
    return docs


def new_agent(tree, docs=None):
    FakeEnv.current = {"GorillaFileSystem": FakeGorilla(tree)}
    saved = A.Env
    A.Env = FakeEnv
    try:
        return A.MultiTurnAgent({"id": "state_0",
                                 "involved_classes": ["GorillaFileSystem"]},
                                "multi_turn_base", docs or fs_docs())
    finally:
        A.Env = saved


def flat(steps):
    return [call for step in steps for call in step]


def _mv_noop(call):
    args = ast.parse(call, mode="eval").body.keywords
    values = {kw.arg: ast.literal_eval(kw.value) for kw in args}
    return values.get("source") == values.get("destination")


# -- state carried across turns ---------------------------------------------
agent = new_agent({"documents": {"notes.txt": "alpha\nbeta"}})
agent.turn("go into the documents folder")
gate("cwd is carried out of the turn",
     agent.state.cwd == "/documents", agent.state.cwd)
agent.turn("list all files including hidden ones")
gate("listed files become open references",
     "notes.txt" in agent.state.open_files, agent.state.open_files)
carried = agent.state
agent.turn("what is the current directory")
gate("the next turn starts from the same cwd",
     agent.states[-1].cwd == carried.cwd == "/documents",
     (agent.states[-1].cwd, carried.cwd))
gate("open files survive a turn that names none",
     "notes.txt" in agent.states[-1].open_files,
     agent.states[-1].open_files)
gate("the active state is the last completed one",
     agent.state is agent.states[-1])

# -- an empty lexical turn resolves from state -------------------------------
agent = new_agent({"documents": {"report.txt": "charlie\nalpha\nbravo"}})
agent.turn("go into documents and list all the files")
steps = agent.turn("it could benefit from having its lines sorted")
calls = flat(steps)
gate("sort is planned for the file the conversation has open",
     any(call.startswith("sort(") and "report.txt" in call for call in calls),
     calls)
gate("the sort turn leaves nothing pending", not agent.pending,
     [str(p) for p in agent.pending])

# -- two-file diff from state, and no duplicate move -------------------------
agent = new_agent({
    "documents": {"previous_report.pdf": "old line",
                  "temp": {"final_report.pdf": "new line"}}})
agent.turn("go into the temp folder and list all files")
agent.turn("move 'previous_report.pdf' from documents into the temp folder")
steps = agent.turn("juxtapose it with the other report to detect alterations")
calls = flat(steps)
moves = [call for call in calls if call.startswith("mv(")]
gate("the comparison resolves both files from state",
     any(call.startswith("diff(") and "final_report.pdf" in call
         and "previous_report.pdf" in call for call in calls), calls)
gate("the diff enters the directory that holds both files",
     any(call == "cd(folder='temp')" for call in calls), calls)
all_moves = [call for call in flat(agent.states[-1].steps)
             if call.startswith("mv(")]
gate("no move is planned twice",
     len(all_moves) == len(set(all_moves)), all_moves)
gate("no rename is planned onto itself",
     not any(_mv_noop(call) for call in all_moves), all_moves)


# -- copy + rename recovery --------------------------------------------------
agent = new_agent({"documents": {"TeamNotes.txt": "fresh ideas",
                                 "Archived": {}}})
agent.turn("go into documents and read 'TeamNotes.txt'")
steps = agent.turn("copy it over to the archive directory under the name "
                   "IdeasArchive.txt while keeping the original intact")
calls = flat(steps)
gate("the copy lands in the archive directory",
     "cp(source='TeamNotes.txt', destination='Archived')" in calls, calls)
gate("the copy is renamed inside the archive",
     calls[-1] == "mv(source='TeamNotes.txt', destination='IdeasArchive.txt')",
     calls)
root = agent.env.instances["GorillaFileSystem"].root
archived = root.contents["documents"].contents["Archived"].contents
gate("the original stays and the renamed copy exists",
     "TeamNotes.txt" in root.contents["documents"].contents
     and "IdeasArchive.txt" in archived,
     list(archived))
steps = agent.turn("peek at what is stored in 'IdeasArchive.txt'")
gate("the next turn reads the renamed copy",
     any("IdeasArchive.txt" in call for call in flat(steps)), flat(steps))

# -- grammar/schema fallback hook --------------------------------------------
FakeEnv.current = {}
saved = A.Env
A.Env = FakeEnv
try:
    clock = A.MultiTurnAgent(
        {"id": "hook_0", "involved_classes": ["ClockAPI"]},
        "multi_turn_base",
        [{"name": "get_current_time", "description": "Get the current time.",
          "parameters": {"type": "dict", "properties": {},
                         "required": []}, "_class": "ClockAPI"}])
    seen = {}

    def hook(agent, clause, state):
        seen["state"] = state
        return [A.Call("get_current_time", {})]

    clock.set_fallback_planner(hook)
    steps = clock.turn("hmm, do the thing")
    gate("a wired fallback plans an unmatched clause",
         flat(steps) == ["get_current_time()"], flat(steps))
    gate("the fallback receives the carried state",
         seen.get("state") is clock.state)
    clock.set_fallback_planner(lambda agent, clause, state: None)
    steps = clock.turn("hmm, do the thing")
    gate("a declining fallback plans nothing", steps == [], steps)
finally:
    A.Env = saved

# -- an empty turn still runs a pending action state completes --------------
FakeEnv.current = {"BankAPI": BankStub()}
saved = A.Env
A.Env = FakeEnv
try:
    bank = A.MultiTurnAgent(
        {"id": "resume_0", "involved_classes": ["BankAPI"]},
        "multi_turn_base",
        [{"name": "get_account_info",
          "description": "Look up the account information.",
          "parameters": {"type": "dict", "properties": {}, "required": []},
          "_class": "BankAPI"},
         {"name": "transfer",
          "description": "Transfer an amount between accounts.",
          "parameters": {"type": "dict",
                         "properties": {"amount": {"type": "number"},
                                        "account_id": {"type": "string"}},
                         "required": ["amount", "account_id"]},
                         "_class": "BankAPI"}])
    bank.turn("transfer 25")
    gate("the incomplete transfer is pending", len(bank.pending) == 1,
         [str(p) for p in bank.pending])
    bank.turn("check my account information")
    steps = bank.turn("go ahead")
    gate("the empty turn resumes the pending transfer from state",
         any(call.startswith("transfer(") and "account_id=" in call
             for call in flat(steps)), flat(steps))
finally:
    A.Env = saved

# -- schema-constrained fallback --------------------------------------------
FakeEnv.current = {}
saved = A.Env
A.Env = FakeEnv
try:
    member = A.MultiTurnAgent(
        {"id": "schema_0", "involved_classes": ["MemberAPI"]},
        "multi_turn_base",
        [{"name": "enroll_member",
          "description": "Enroll a member in the programme.",
          "parameters": {"type": "dict",
                         "properties": {"first_name": {"type": "string"},
                                        "last_name": {"type": "string"}},
                         "required": ["first_name", "last_name"]},
          "_class": "MemberAPI"}])
    steps = member.turn("my first name is Ada and my last name is Lovelace")
    gate("named slots build the call the paraphrase missed",
         flat(steps) == ["enroll_member(first_name='Ada', "
                         "last_name='Lovelace')"], flat(steps))
finally:
    A.Env = saved

# -- supervised method selector (opt-in) ----------------------------------
saved_select = os.environ.get("REBAR_METHOD_SELECT")
os.environ["REBAR_METHOD_SELECT"] = "1"
agent = new_agent({"a.txt": "x", "backup": {}})
ranked = [(9.0, 0.0, agent.method("mv")), (8.0, 0.0, agent.method("cp"))]
fake = types.ModuleType("organ.method_select")
fake.FEATURE_NAMES = ("cq_ok",)


class _NoCq:
    def feature_matrix(self, query, specs, prior=None):
        import numpy as np
        return list(specs), np.zeros((len(specs), 1))


class _WithCq:
    def feature_matrix(self, query, specs, prior=None):
        import numpy as np
        return list(specs), np.ones((len(specs), 1))

    def rank(self, query, specs, top_k=None, prior=None):
        return [("mv", 1.0)]


real_organ = sys.modules.get("organ.method_select")
try:
    fake.get_method_selector = lambda: _NoCq()
    sys.modules["organ.method_select"] = fake
    gate("the selector is opt-in", A._method_select_on())
    gate("the selector abstains without its CQ evidence",
         agent._selected_method("move a.txt", ranked) is None)
    fake.get_method_selector = lambda: _WithCq()
    gate("the selector answers with CQ evidence",
         agent._selected_method("move a.txt", ranked) is agent.method("mv"))
finally:
    if real_organ is not None:
        sys.modules["organ.method_select"] = real_organ
    else:
        sys.modules.pop("organ.method_select", None)
    if saved_select is None:
        os.environ.pop("REBAR_METHOD_SELECT", None)
    else:
        os.environ["REBAR_METHOD_SELECT"] = saved_select

# -- mutation oracle --------------------------------------------------------
agent = new_agent({"a.txt": "x", "backup": {}})
inst = agent.env.instances["GorillaFileSystem"]
results, digest = agent.replay([A.Call("mkdir", {"dir_name": "ghost"})])
gate("replay runs on a snapshot, not the real tree",
     "ghost" not in inst.root.contents
     and not A.error_of(results[0]), (inst.root.contents, results))
gate("replay reports the state the calls produced",
     "ghost" in json.dumps(digest), str(digest)[:120])
chosen = agent._pick_effective([
    [A.Call("cp", {"source": "missing.txt", "destination": "backup"})],
    [A.Call("cp", {"source": "a.txt", "destination": "backup"})],
])
gate("the oracle picks the candidate the environment accepts",
     chosen and chosen[0].args.get("source") == "a.txt", chosen)
clean = agent._oracle_repair(
    [A.Call("cp", {"source": "a.txt", "destination": "backup"})])
gate("a clean plan passes the oracle unchanged",
     [call.render() for call in clean] ==
     ["cp(source='a.txt', destination='backup')"], clean)

# -- directory deletion ordering --------------------------------------------
agent = new_agent({"documents": {"Drafts": {"a.txt": "a", "b.txt": "b"}}})
steps = agent.turn("delete all the files in the 'Drafts' directory including "
                   "the directory")
calls = flat(steps)
gate("the directory is left before rmdir",
     calls == ["cd(folder='documents')", "cd(folder='Drafts')",
               "rm(file_name='a.txt')",
               "rm(file_name='b.txt')", "cd(folder='..')",
               "rmdir(dir_name='Drafts')"], calls)

# -- travel route and money from the turn --------------------------------
class TravelStub:
    airports = {"Rivermist": "RMS", "Stonebrook": "SBK",
                "San Francisco": "SFO", "Los Angeles": "LAX"}

    def get_nearest_airport_by_city(self, location):
        return {"nearest_airport": self.airports.get(location, "Unknown")}

    def get_flight_cost(self, travel_from, travel_to, travel_date,
                        travel_class):
        return {"travel_cost_list": [400.0]}

    def compute_exchange_rate(self, base_currency, target_currency, value):
        return {"exchanged_value": float(value) / 1.25}

    def set_budget_limit(self, access_token, budget_limit):
        return {"budget_limit": budget_limit}


def travel_docs():
    return [
        {"name": "get_nearest_airport_by_city",
         "description": "Get the nearest airport to a city.",
         "parameters": {"type": "dict",
                        "properties": {"location": {
                            "type": "string",
                            "description": "The city. [Enum]: Rivermist, "
                                           "Stonebrook, San Francisco, "
                                           "Los Angeles"}},
                        "required": ["location"]},
         "_class": "TravelAPI"},
        {"name": "get_flight_cost",
         "description": "Estimate the cost of a flight.",
         "parameters": {"type": "dict",
                        "properties": {
                            "travel_from": {"type": "string"},
                            "travel_to": {"type": "string"},
                            "travel_date": {"type": "string"},
                            "travel_class": {"type": "string"}},
                        "required": ["travel_from", "travel_to",
                                     "travel_date", "travel_class"]},
         "_class": "TravelAPI"},
        {"name": "compute_exchange_rate",
         "description": "Convert an amount between currencies.",
         "parameters": {"type": "dict",
                        "properties": {
                            "base_currency": {"type": "string"},
                            "target_currency": {"type": "string"},
                            "value": {"type": "number"}},
                        "required": ["base_currency", "target_currency",
                                     "value"]},
         "_class": "TravelAPI"},
        {"name": "set_budget_limit",
         "description": "Set the travel budget limit.",
         "parameters": {"type": "dict",
                        "properties": {
                            "access_token": {"type": "string"},
                            "budget_limit": {"type": "number"}},
                        "required": ["access_token", "budget_limit"]},
         "_class": "TravelAPI"},
    ]


FakeEnv.current = {"TravelAPI": TravelStub()}
saved = A.Env
A.Env = FakeEnv
try:
    travel = A.MultiTurnAgent(
        {"id": "travel_0", "involved_classes": ["TravelAPI"]},
        "multi_turn_base", travel_docs())
    travel.turn("Arrange travel from Rivermist to Stonebrook on 2024-11-15 "
                "in business class and tell me the cost.")
    gate("a flight plan is pointed at the cities the turn names",
         any(call.startswith("get_flight_cost(travel_from='RMS'")
              and "travel_to='SBK'" in call for call in travel.env.calls),
         travel.env.calls)
    travel.turn("I have 400 USD and want EUR, then set my budget with token "
                "'tok123'.")
    gate("the exchange uses the amount next to its currency",
         any(call.startswith("compute_exchange_rate(")
             and "value=400.0" in call and "base_currency='USD'" in call
             and "target_currency='EUR'" in call
             for call in travel.env.calls), travel.env.calls)
    gate("the budget follows the exchanged value",
         travel.env.calls[-1].startswith("set_budget_limit(")
         and "budget_limit=320.0" in travel.env.calls[-1]
         and "access_token='tok123'" in travel.env.calls[-1],
         travel.env.calls[-1])
finally:
    A.Env = saved

print()
print("FAILURES", fails)
sys.exit(1 if fails else 0)
