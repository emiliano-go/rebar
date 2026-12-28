"""Synthetic multi-step tasks with real chaining, executed and checked in code.

Each episode has a world (entities with ids and attributes), a tool catalogue, one or more
user turns, and goals. A goal needs values that only exist in earlier results (an id from a
search, an amount from a lookup), some worlds need a login first, and later turns may say
"that <noun>". Success is judged on what actually happened, not on matching a script.
Domains are split: the held-out ones never appear in training.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any

from organ.internal.goals import split

FIRST = ["Ana", "Bruno", "Carla", "Dario", "Elena", "Felix", "Gina", "Hugo", "Ines", "Jonas",
         "Kira", "Liam", "Mara", "Nils", "Olga", "Pablo", "Rosa", "Sven", "Tala", "Victor"]
TITLE = ["Falcon", "Harbor", "Juniper", "Meridian", "Cobalt", "Lantern", "Orchid", "Summit",
         "Walnut", "Zephyr", "Granite", "Saffron", "Delta", "Ember", "Quartz", "Willow"]

# noun, attribute, actions: (verb, request phrase, extra argument or None, argument kind)
DOMAINS: dict[str, dict[str, Any]] = {
    "invoice": {"attr": "amount", "actions": [("pay", "pay", None), ("void", "void", None),
                ("add_note", "add the note '{v}' to", "note")]},
    "order": {"attr": "total", "actions": [("cancel", "cancel", None), ("ship", "ship", None),
              ("add_note", "add the note '{v}' to", "note")]},
    "document": {"attr": "size", "actions": [("delete", "delete", None),
                 ("archive", "archive", None), ("move", "move to folder '{v}'", "folder")]},
    "event": {"attr": "date", "actions": [("cancel", "cancel", None),
              ("confirm", "confirm", None), ("reschedule", "move to {v}", "date")]},
    "account": {"attr": "balance", "actions": [("freeze", "freeze", None),
                ("close", "close", None), ("set_limit", "set a limit of {v} on", "limit")]},
    "product": {"attr": "price", "actions": [("discontinue", "discontinue", None),
                ("restock", "restock {v} units of", "quantity")]},
    "contact": {"attr": "email", "actions": [("block", "block", None),
                ("add_tag", "tag with '{v}'", "tag")]},
    "playlist": {"attr": "length", "actions": [("shuffle", "shuffle", None),
                 ("rename", "rename to '{v}'", "title")]},
    "ticket": {"attr": "priority", "actions": [("close", "close", None),
               ("escalate", "escalate", None), ("assign", "assign to {v}", "assignee")]},
    "flight": {"attr": "fare", "actions": [("book", "book", None), ("check_in", "check in for", None),
               ("set_seat", "take seat {v} on", "seat")]},
    "vehicle": {"attr": "mileage", "actions": [("start", "start", None), ("lock", "lock", None),
                ("refuel", "put {v} liters into", "liters")]},
}
# Name-addressed domains: the tool takes the name itself, no id lookup. `boxed` ones live in
# a container that has to be opened before anything inside can be touched.
DIRECT: dict[str, dict[str, Any]] = {
    "recipe": {"boxed": "cookbook", "actions": [("print", "print", None), ("remove", "remove", None),
               ("rate", "give {v} stars to", "stars"), ("copy_to", "copy to '{v}'", "target")]},
    "photo": {"boxed": "album", "actions": [("remove", "remove", None), ("share", "share with {v}", "person"),
              ("rename", "rename to '{v}'", "title")]},
    "note": {"boxed": "notebook", "actions": [("read", "read me", None), ("pin", "pin", None),
             ("append", "append the line '{v}' to", "line"), ("remove", "remove", None)]},
    "song": {"boxed": "", "actions": [("play", "play", None), ("like", "like", None),
             ("queue", "queue", None)]},
    "device": {"boxed": "", "actions": [("restart", "restart", None), ("unpair", "unpair", None),
               ("set_volume", "set the volume to {v} on", "level")]},
    "course": {"boxed": "", "actions": [("enroll", "enroll me in", None), ("drop", "drop", None),
               ("rate", "give {v} stars to", "stars")]},
    "plant": {"boxed": "greenhouse", "actions": [("water", "water", None), ("repot", "repot", None),
              ("feed", "give {v} grams of food to", "grams")]},
}
_OPEN = [("open_{c}", "Open a {c} and make it the current one. Its contents can only be used while it is open."),
         ("enter_{c}", "Go into a {c}; needed before working with what is inside."),
         ("select_{c}", "Choose the current {c}.")]
_LIST = [("list_{n}s", "Show the {n}s in the current place."), ("show_all_{n}s", "List every {n}.")]
_STORY = ["", "", "", "I have been tidying up all morning. ", "Quick one before my meeting. ",
          "My colleague asked about this yesterday, so: ", "We are short on time today. ",
          "I keep forgetting to do this. ", "Nothing urgent, but "]
_WHY = ["", "", "", "", " so the team stays in the loop", " before the end of the day",
        ", it has been on my list for a while", ". Thanks a lot"]

HELDOUT = ("ticket", "flight", "vehicle", "plant")

# Many invented domains from plain word lists, so the ranker cannot memorise tool names.
_NOUNS = """report survey budget voucher parcel shipment warranty lease permit badge locker desk room
printer server router sensor camera drone scooter bicycle boat cabin hotel table menu dish wine coffee
garden tree pet horse clinic patient prescription lesson exam grade student teacher book chapter poem
movie episode podcast channel stream gallery painting sculpture exhibit museum club member team match
tournament player coach league workout route trail map landmark station train bus ferry taxi ride
package plan subscription license certificate contract clause policy claim refund receipt coupon
gift wishlist cart basket shelf bin crate pallet warehouse supplier vendor client lead deal campaign
ad banner newsletter draft template form poll vote comment review thread board card sprint task bug
release build branch commit pipeline dataset model query dashboard chart widget alert rule webhook
token certificate backup snapshot volume image container cluster node job queue topic schema record
folder page slide deck sheet cell column row filter view layout theme font icon sticker emoji avatar
profile badge reward streak goal habit reminder alarm timer meeting agenda minute decision risk issue""".split()
_VERBS = """archive duplicate publish unpublish approve reject flag unflag merge split sync export import
download upload refresh reset renew revoke suspend resume enable disable hide reveal lock unlock mute
unmute follow unfollow subscribe unsubscribe bookmark report verify validate submit withdraw reserve
release dispatch collect return inspect calibrate deploy retire restore purge tag untag star unstar
claim escalate close reopen schedule postpone activate deactivate link unlink clone preview""".split()
_EXTRA = [("assign", "assign to {v}", "person"), ("rename", "rename to '{v}'", "title"),
          ("move", "move to '{v}'", "target"), ("annotate", "add the note '{v}' to", "note"),
          ("rate", "give {v} stars to", "stars"), ("set_level", "set the level to {v} on", "level"),
          ("set_date", "set the date {v} on", "date"), ("order", "order {v} units of", "quantity")]
_ATTRS = ["status", "owner_code", "price", "size", "score", "version", "deadline", "rating", "count"]
_BOXES = ["workspace", "shelf", "library", "project", "drawer", "collection", "vault", "binder"]


# General operations on named things. X and Y are the two names a request carries.
OPS: dict[str, dict[str, Any]] = {
    "move": {"slots": ["X", "Y"], "args": ("source", "destination"), "meaning": "move X into Y",
             "phrase": "move {X} into {Y}"},
    "copy": {"slots": ["X", "Y"], "args": ("source", "destination"), "meaning": "copy X to Y",
             "phrase": "copy {X} to {Y}"},
    "compare": {"slots": ["X", "Y"], "args": ("first", "second"),
                "meaning": "compare X with Y and show the differences", "phrase": "compare {X} with {Y}"},
    "search_text": {"slots": ["X", "Y"], "args": ("file_name", "pattern"),
                    "meaning": "search inside X for the text Y", "phrase": "look for '{Y}' inside {X}"},
    "sort_lines": {"slots": ["X"], "args": ("file_name",), "meaning": "sort the lines of X",
                   "phrase": "sort the lines of {X}"},
    "show_end": {"slots": ["X"], "args": ("file_name",), "meaning": "show the last lines of X",
                 "phrase": "show me the end of {X}"},
    "count_lines": {"slots": ["X"], "args": ("file_name",), "meaning": "count the lines in X",
                    "phrase": "count the lines in {X}"},
    "make_folder": {"slots": ["X"], "args": ("dir_name",), "meaning": "create a new folder called X",
                    "phrase": "make a new folder called {X}"},
    "enter_folder": {"slots": ["X"], "args": ("folder",), "meaning": "go into the folder X",
                     "phrase": "go into the {X} folder"},
    "new_file": {"slots": ["X"], "args": ("file_name",), "meaning": "create an empty file called X",
                 "phrase": "create a file called {X}"},
}
_OP_NAMES = {"move": ("mv", "move_item", "relocate"), "copy": ("cp", "copy_item", "duplicate_file"),
             "compare": ("diff", "compare_files", "show_differences"),
             "search_text": ("grep", "search_in_file", "find_text"),
             "sort_lines": ("sort", "order_lines", "sort_file"),
             "show_end": ("tail", "last_lines", "read_end"),
             "count_lines": ("wc", "line_count", "count_file"),
             "make_folder": ("mkdir", "create_folder", "new_directory"),
             "enter_folder": ("cd", "open_folder", "change_directory"),
             "new_file": ("touch", "create_file", "make_file")}
_UNSERVED = ["sing me a song", "what do you think about all this", "book a table on the moon",
             "tell me a joke while you are at it", "call my landlord", "paint the fence",
             "predict next week's lottery numbers", "make sure everything is fine",
             "remember that I like tea", "thanks for your help"]
_LS = [("ls", "List the contents of the current directory."),
       ("list_files", "Show the files and folders in the current folder."),
       ("list_directory", "List everything in the current working directory."),
       ("dir", "Display what is inside the current directory.")]
_CREATE = [". Make sure to create the directory", ". Create that folder first if it is not there",
           " (make the folder if needed)", ". Be sure the folder exists, creating it",
           ", creating the directory beforehand"]
_EXT = ["txt", "pdf", "csv", "md", "log", "docx"]
_STEMS = ["report", "notes", "budget", "summary", "draft", "minutes", "plan", "data", "letter",
          "invoice_list", "final_report", "previous_report", "todo", "results"]
WORDING: dict[str, dict[str, list[str]]] = {}


def load_wording() -> None:
    path = __file__.rsplit("/", 1)[0] + "/wording.json"
    try:
        with open(path) as fh:
            WORDING.update(json.load(fh))
    except FileNotFoundError:
        pass  # templates only until the wording file has been generated


def _said(rng: random.Random, verb: str, fallback: str, x: str, y: str = "") -> str:
    lines = [x for x in WORDING.get(verb, {}).get("requests") or []
             if len(split(x.strip().rstrip(".!?"))) == 1]
    if lines and rng.random() < 0.75:
        line = rng.choice(lines).strip().rstrip(".!?")
        return re.sub(r"\b([XY])\b", lambda m: x if m.group(1) == "X" else y, line)
    return fallback


def _described(rng: random.Random, verb: str, fallback: str) -> str:
    lines = WORDING.get(verb, {}).get("descriptions") or []
    return rng.choice(lines) if lines and rng.random() < 0.75 else fallback


def ops_episode(rng: random.Random, held_out: bool = False) -> "Episode":
    """A workspace of files and folders: act on names directly, some with two names."""
    stems = rng.sample(_STEMS, 6)
    files = [f"{s}.{rng.choice(_EXT)}" for s in stems[:4]]
    folders = rng.sample(["temp", "archive", "reports", "backup", "projects", "old", "shared"], 2)
    pool = sorted(OPS)
    chosen = pool[7:] + rng.sample(pool[:7], 5) if held_out else rng.sample(pool, rng.randint(6, 10))
    style = rng.randrange(3)
    meta: dict[str, tuple[str, str, str]] = {}
    tools: list[dict[str, Any]] = []
    for key in chosen:
        op = OPS[key]
        name = _OP_NAMES[key][style]
        params = {a: _param("string", f"the {a.replace('_', ' ')}") for a in op["args"]}
        tools.append(_tool(name, _described(rng, key, op["meaning"].replace("X", "a file")
                                            .replace("Y", "another").capitalize()), **params))
        meta[name] = ("op", "file", key)
    for d in rng.sample(list(TRAIN), rng.choice([0, 1, 2])):  # tools nobody will need
        source = DOMAINS.get(d) or DIRECT[d]
        for verb, _, _ in source["actions"]:
            name = f"{verb}_{d}"
            tools.append(_tool(name, f"{verb.replace('_', ' ').capitalize()} the {d}.",
                               name=_param("string", f"the {d}'s name")))
            meta[name] = ("distractor", d, verb)
    rng.shuffle(tools)
    boxed = "enter_folder" in chosen and rng.random() < 0.6
    ext4 = rng.choice(_EXT)
    workdir = rng.choice(["documents", "workspace", "home_files", "research"])
    inside = [*files, *folders, f"{stems[4]}.{ext4}"]  # everything the work concerns
    homes = {("file", f): workdir for f in inside} if boxed else {}
    present = [f for f in folders if rng.random() < 0.5]  # the others do not exist yet
    place = workdir if boxed else ""
    tree: dict[str, set[str]] = {"": set(), place: set()}
    tree[place] |= set(files) | set(present)
    if boxed:
        tree[""] |= {workdir} | set(rng.sample(["music", "pictures", "misc"], rng.randint(0, 2)))
    for folder in (*present, *(tree[""] - {workdir} - set(files))):
        tree.setdefault(folder, set())
    if rng.random() < 0.75:  # most shells can list where they are
        listing, text = rng.choice(_LS)
        tools.insert(rng.randrange(len(tools) + 1), _tool(listing, text))
        meta[listing] = ("observe", "file", "")
    turns, goals, said, used = [], [], [], set()
    previous, gone, entered = "", set(), False
    made: set[str] = set(present)
    for _turn in range(rng.choice([1, 2, 2, 3])):
        batch, phrases, cores = [], [], []
        for _ in range(rng.choice([1, 1, 2, 3])):
            if entered:  # after moving elsewhere the listed files are out of reach
                break
            if rng.random() < 0.12:  # asks for something no tool does: the right move is to stop
                phrases.append(rng.choice(_UNSERVED))
                cores.append(phrases[-1])
                batch.append(Goal("none", "file", phrases[-1]))
                continue
            key = rng.choice(chosen)
            op = OPS[key]
            left = [f for f in files if f not in gone]
            y, create, suffix = "", False, ""
            if key == "make_folder":
                new = [f for f in folders if f not in made]
                if not new:
                    continue
                x = rng.choice(new)
            elif key == "enter_folder":
                if not present:
                    continue
                x = rng.choice(present)
            elif key == "new_file":
                x = f"{stems[4]}.{ext4}"
            elif not left:
                continue
            else:
                x = previous if previous in left and rng.random() < 0.4 else rng.choice(left)
                previous = x
            if "Y" in op["slots"]:
                if key == "search_text":
                    y = rng.choice(["budget analysis", "deadline", "total", "Q3", "action item"])
                elif key == "compare":
                    others = [f for f in left if f != x]
                    if not others:
                        continue
                    y = rng.choice(others)
                else:
                    y = rng.choice(folders)
                    if y not in made:
                        if "make_folder" not in chosen:
                            continue
                        create, suffix = True, rng.choice(_CREATE)
            if (key, x, y) in used:
                continue
            used.add((key, x, y))
            phrase = _said(rng, key, op["phrase"].format(X=x, Y=y), x, y)
            box = homes.get(("file", x), "")
            if box and not any(g.box == box for gs in goals for g in gs) \
                    and not any(g.box == box for g in batch):
                phrase += rng.choice([f" in {box}", f" (it is in the {box} folder)",
                                      f" inside the {box} directory", f" within {box}"])
            elif not boxed and rng.random() < 0.1:
                phrase += " in the current directory"
            cores.append(phrase)
            phrases.append(phrase + suffix)
            batch.append(Goal("op", "file", x, key, y or None, box=box, create=create))
            if key == "move":
                gone.add(x)
            if key == "make_folder":
                made.add(x)
            if create:
                made.add(y)
            if key == "enter_folder":
                entered = True
        if not batch:
            continue
        text = phrases[0]
        for p in phrases[1:]:
            text += rng.choice([", then ", " and ", ". Also ", ", and after that "]) + p
        text = rng.choice(_STORY) + rng.choice(["", "Please ", "Can you "]) + text + rng.choice(_WHY)
        turns.append(text if re.match(r"\S+\.\w", text) else text[0].upper() + text[1:])
        goals.append(batch)
        said.append(cores)  # without the "create it first" rider
    if not turns:
        return ops_episode(rng, held_out)
    return Episode(tools=tools, turns=turns, goals=goals, meta=meta, entities={},
                   needs_login=False, user="", homes=homes, phrases=said, tree=tree)


def _invent() -> None:
    rng = random.Random(1234)
    nouns = [n for n in dict.fromkeys(_NOUNS) if n not in DOMAINS and n not in DIRECT
             and n not in HELDOUT]
    for noun in nouns:
        actions = [(v, v.replace("_", " "), None) for v in rng.sample(_VERBS, rng.randint(2, 4))]
        actions += rng.sample(_EXTRA, rng.choice([0, 1, 1, 2]))
        if rng.random() < 0.5:
            DOMAINS[noun] = {"attr": rng.choice(_ATTRS), "actions": actions}
        else:
            box = rng.choice(["", "", *_BOXES])
            DIRECT[noun] = {"boxed": box and f"{noun}_{box}", "actions": actions}


_invent()
load_wording()
TRAIN = tuple(d for d in (*DOMAINS, *DIRECT) if d not in HELDOUT)

_FIND = [("find_{n}", "Look up a {n} by its name and return its {n}_id."),
         ("search_{n}s", "Search {n}s by name; gives back the {n}_id."),
         ("{n}_lookup", "Get the identifier of the {n} with a given name."),
         ("resolve_{n}", "Turn a {n} name into its {n}_id.")]
_GET = [("get_{n}", "Read the details of a {n}, including its {a}."),
        ("{n}_details", "Show information such as the {a} of a {n}."),
        ("fetch_{n}_info", "Return the {a} and other fields of the {n}.")]
_ACT = ["{v}_{n}", "{n}_{v}", "do_{v}_{n}"]
_SEND = [("send_message", "Send a text message to a person.", "recipient", "body"),
         ("notify", "Tell someone something.", "to", "text"),
         ("post_dm", "Deliver a direct message.", "user", "message")]
_LOGIN = [("login", "Sign in. Needed before other operations work."),
          ("authenticate", "Authenticate the user; required before using the system."),
          ("open_session", "Start a session, which every other operation needs.")]


def _param(kind: str, desc: str) -> dict[str, Any]:
    return {"type": kind, "description": desc}


def _tool(tool_name: str, desc: str, /, **params: dict[str, Any]) -> dict[str, Any]:
    return {"name": tool_name, "description": desc,
            "parameters": {"type": "object", "properties": params, "required": list(params)}}


@dataclass(frozen=True)
class Goal:
    kind: str  # act | read | tell
    domain: str
    name: str  # entity name
    action: str = ""
    value: Any = None
    person: str = ""
    box: str = ""
    create: bool = False  # the destination folder has to be made first


@dataclass
class Episode:
    tools: list[dict[str, Any]]
    turns: list[str]
    goals: list[list[Goal]]  # per turn
    meta: dict[str, tuple[str, str, str]]  # tool name -> (role, domain, action)
    entities: dict[tuple[str, str], dict[str, Any]]
    needs_login: bool
    user: str
    boxes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    homes: dict[tuple[str, str], str] = field(default_factory=dict)
    logged_in: bool = False
    effects: list[tuple] = field(default_factory=list)
    reads: set[tuple[str, str]] = field(default_factory=set)
    opened: str = ""
    phrases: list[list[str]] = field(default_factory=list)  # aligned with goals
    tree: dict[str, set[str]] = field(default_factory=dict)  # place -> names in it

    def execute(self, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        result, failed = self._execute(name, args)
        if not failed and result in ({"ok": True}, {"sent": True}):
            values = [str(v) for v in args.values()] or [name]
            style = random.Random(f"{name}{values}{len(self.effects)}")
            result = style.choice([
                {"ok": True}, {}, None, "done", "Success", {"status": "success"},
                {"result": f"'{values[0]}' {name.replace('_', ' ')} completed."},
                {"message": f"{values[-1]} updated"}, f"{values[0]}: operation successful",
                {"result": "None"}, {"id": values[0], "state": "changed"}])
        return result, failed

    def _execute(self, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        role, domain, action = self.meta[name]
        if role == "observe":
            return {"current_directory_content": sorted(self.tree[self.opened])}, False
        if role == "login":
            self.logged_in = str(args.get("user")) == self.user
            return ({"ok": True}, False) if self.logged_in else ({"error": "unknown user"}, True)
        if self.needs_login and not self.logged_in:
            return {"error": "not logged in"}, True
        if role == "open":
            box = str(args.get("name"))
            if box not in self.boxes.get(domain, ()):
                return {"error": "nothing with that name"}, True
            self.opened = box
            return {"current": box}, False
        if role == "list":
            return {"items": sorted(n for (d, n), b in self.homes.items()
                                    if d == domain and b in ("", self.opened))}, False
        if role == "direct":
            name = str(args.get("name"))
            home = self.homes.get((domain, name))
            if home is None:
                return {"error": f"no {domain} with that name"}, True
            if home and home != self.opened:
                return {"error": f"{name} is not in the current place"}, True
            extra = [v for k, v in args.items() if k != "name"]
            self.effects.append(("act", domain, name, action, str(extra[0]) if extra else ""))
            return {"ok": True}, False
        if role == "op":
            return self._op(action, [str(args.get(a, "")) for a in OPS[action]["args"]])
        if role == "distractor":
            self.effects.append(("distractor", name))
            return {"ok": True}, False
        if role == "find":
            entity = self.entities.get((domain, str(args.get("name"))))
            if entity is None:
                return {"error": f"no {domain} with that name"}, True
            return {f"{domain}_id": entity["id"]}, False
        if role == "send":
            values = list(args.values())
            self.effects.append(("tell", str(values[0]), str(values[1])))
            return {"sent": True}, False
        ident = str(args.get(f"{domain}_id"))
        match = [(k, e) for k, e in self.entities.items() if k[0] == domain and e["id"] == ident]
        if not match:
            return {"error": f"unknown {domain}_id"}, True
        (_, ename), entity = match[0]
        if role == "get":
            self.reads.add((domain, ename))
            return {f"{domain}_id": ident, "name": ename, DOMAINS[domain]["attr"]: entity["attr"]}, False
        extra = [v for k, v in args.items() if k != f"{domain}_id"]
        self.effects.append(("act", domain, ename, action, str(extra[0]) if extra else ""))
        return {"ok": True}, False

    def _op(self, action: str, values: list[str]) -> tuple[Any, bool]:
        """File operations on a small folder tree, with the usual shell failures."""
        here, first = self.tree[self.opened], values[0]
        if action in ("make_folder", "new_file"):
            if first in here:
                return {"error": f"{first}: already exists"}, True
            here.add(first)
            if action == "make_folder":
                self.tree[first] = set()
        elif action == "enter_folder":
            if first not in here or first not in self.tree:
                return {"error": f"{first}: no such directory"}, True
            self.opened = first
            self.effects.append(("op", "enter_folder", first))
            return {"current_directory": first}, False
        else:
            read = values if action == "compare" else values[:1]
            missing = next((v for v in read if v not in here), None)
            if missing is not None:
                return {"error": f"{missing}: no such file in the current directory"}, True
            if action in ("move", "copy"):
                target = values[1]
                if target in here and target in self.tree:
                    self.tree[target].add(first)
                else:  # no such folder: the file is renamed, which nobody asked for
                    self.effects.append(("op", "rename", first, target))
                    here.add(target)
                if action == "move":
                    here.discard(first)
        self.effects.append(("op", action, *values))
        return {"ok": True}, False

    def solved(self, turn: int) -> bool:
        """Goals of this turn and all before happened, and nothing else was changed."""
        wanted = []
        for goals in self.goals[: turn + 1]:
            for g in goals:
                if g.kind == "none":
                    continue
                if g.kind == "op":
                    wanted.append(("op", g.action, g.name, *([str(g.value)] if g.value else [])))
                    if g.box:  # going there was part of the job
                        wanted.append(("op", "enter_folder", g.box))
                    if g.create:
                        wanted.append(("op", "make_folder", str(g.value)))
                    continue
                if g.kind == "act":
                    wanted.append(("act", g.domain, g.name, g.action,
                                   "" if g.value is None else str(g.value)))
                elif g.kind == "tell":
                    wanted.append(("tell", g.person,
                                   str(self.entities[(g.domain, g.name)]["attr"])))
                elif (g.domain, g.name) not in self.reads:
                    return False
        return sorted(set(wanted)) == sorted(set(self.effects)) and len(
            [e for e in self.effects if e[:2] != ("op", "enter_folder")]) == len(
            [w for w in set(wanted) if w[:2] != ("op", "enter_folder")])

    def next_calls(self, goals: list[Goal], turn: int) -> list[tuple[str, dict[str, Any]]]:
        """Every call that is a correct next step for this turn now; empty means finish."""
        by_role = {meta: name for name, meta in self.meta.items()}
        if self.needs_login and not self.logged_in:
            return [(by_role[("login", "", "")], {"user": self.user})]
        out = []
        for g in goals:
            if g.kind == "none":
                continue
            if g.kind == "op":
                values = [g.name] + ([str(g.value)] if g.value else [])
                if g.box and self.opened != g.box and ("op", g.action, *values) not in self.effects:
                    enter = by_role.get(("op", "file", "enter_folder"))
                    out.append((enter, {"folder": g.box}))
                    continue
                if ("op", g.action, *values) not in self.effects:
                    if g.create and ("op", "make_folder", str(g.value)) not in self.effects:
                        out.append((by_role[("op", "file", "make_folder")], {"dir_name": g.value}))
                        continue
                    out.append((by_role[("op", "file", g.action)],
                                dict(zip(OPS[g.action]["args"], values))))
                continue
            if g.domain in DIRECT:
                mark = ("act", g.domain, g.name, g.action, "" if g.value is None else str(g.value))
                if mark in self.effects:
                    continue
                if g.box and self.opened != g.box:
                    out.append((by_role[("open", g.domain, "")], {"name": g.box}))
                    continue
                name = by_role[("direct", g.domain, g.action)]
                props = next(t for t in self.tools if t["name"] == name)["parameters"]["properties"]
                out.append((name, {p: (g.name if p == "name" else g.value) for p in props}))
                continue
            entity = self.entities[(g.domain, g.name)]
            if g.kind == "act" and ("act", g.domain, g.name, g.action,
                                    "" if g.value is None else str(g.value)) in self.effects:
                continue
            if g.kind == "read" and (g.domain, g.name) in self.reads:
                continue
            if g.kind == "tell" and ("tell", g.person, str(entity["attr"])) in self.effects:
                continue
            if not entity["known"]:
                out.append((by_role[("find", g.domain, "")], {"name": g.name}))
                continue
            key = {f"{g.domain}_id": entity["id"]}
            if g.kind == "read":
                out.append((by_role[("get", g.domain, "")], key))
            elif g.kind == "tell":
                if (g.domain, g.name) not in self.reads:
                    out.append((by_role[("get", g.domain, "")], key))
                else:
                    send = by_role[("send", "", "")]
                    who, body = list(next(t for t in self.tools if t["name"] == send)
                                     ["parameters"]["properties"])
                    out.append((send, {who: g.person, body: entity["attr"]}))
            else:
                name = by_role[("act", g.domain, g.action)]
                args = dict(key)
                props = next(t for t in self.tools if t["name"] == name)["parameters"]["properties"]
                for p in props:
                    if p not in args:
                        args[p] = g.value
                out.append((name, args))
        unique = []
        for call in out:
            if call not in unique:
                unique.append(call)
        return unique

    def note(self, name: str, args: dict[str, Any], failed: bool) -> None:
        """Record what the solver learned (an entity id), for gold step computation."""
        role, domain, _ = self.meta[name]
        if role == "find" and not failed:
            self.entities[(domain, str(args["name"]))]["known"] = True


def _value(rng: random.Random, kind: str) -> Any:
    if kind == "note":
        return rng.choice(["urgent", "call back monday", "paid in cash", "needs review"])
    if kind == "folder":
        return rng.choice(["archive", "reports", "old stuff", "taxes"])
    if kind == "date":
        return f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if kind in ("limit", "quantity", "liters"):
        return rng.randint(2, 900)
    if kind == "tag":
        return rng.choice(["vip", "supplier", "family"])
    if kind == "title":
        return rng.choice(["Road Trip", "Focus", "Sunday"])
    if kind in ("assignee", "person"):
        return rng.choice(FIRST)
    if kind == "stars":
        return rng.randint(1, 5)
    if kind in ("level", "grams"):
        return rng.randint(2, 90)
    if kind == "target":
        return rng.choice(["favourites", "shared", "drafts"])
    if kind == "line":
        return rng.choice(["buy milk", "call the bank", "due friday"])
    return f"{rng.randint(1, 30)}{rng.choice('ABCDEF')}"


def _phrase(rng: random.Random, goal: Goal, ref: str) -> str:
    attr = DOMAINS.get(goal.domain, {}).get("attr", "")
    if goal.kind == "read":
        return rng.choice([f"tell me the {attr} of {ref}", f"what is the {attr} of {ref}",
                           f"look up the {attr} for {ref}", f"check {ref}'s {attr}"])
    if goal.kind == "tell":
        return rng.choice([f"send {goal.person} the {attr} of {ref}",
                           f"message {goal.person} with the {attr} of {ref}",
                           f"let {goal.person} know the {attr} of {ref}"])
    verb = next(a for a in (DOMAINS.get(goal.domain) or DIRECT[goal.domain])["actions"]
                if a[0] == goal.action)[1]
    if "{v}" in verb:
        verb = verb.format(v=goal.value)
        head, _, tail = verb.partition(" ")
        if verb.endswith((" to", " on", " of", " into", " for")):
            return f"{verb} {ref}"
        return f"{head} {ref} {tail}"
    return f"{verb} {ref}"


def episode(rng: random.Random, domains: tuple[str, ...]) -> Episode:
    held = domains is HELDOUT
    if rng.random() < (0.35 if not held else 0.0):
        return ops_episode(rng)
    chosen = rng.sample(list(domains), rng.choice([1, 2, 2, 3]))
    needs_login = rng.random() < 0.3
    user = rng.choice(FIRST).lower() + str(rng.randint(1, 99))
    meta: dict[str, tuple[str, str, str]] = {}
    tools: list[dict[str, Any]] = []
    entities: dict[tuple[str, str], dict[str, Any]] = {}

    def add(tool: dict[str, Any], role: str, domain: str = "", action: str = "") -> None:
        meta[tool["name"]] = (role, domain, action)
        tools.append(tool)

    boxes: dict[str, tuple[str, ...]] = {}
    homes: dict[tuple[str, str], str] = {}
    for d in chosen:
        if d in DIRECT:
            spec = DIRECT[d]
            box = spec["boxed"]
            if box:
                boxes[d] = tuple(rng.sample(FIRST, 2)) if rng.random() < 0.2 else tuple(
                    f"{t} {box}" if rng.random() < 0.3 else t.lower() for t in rng.sample(TITLE, 2))
                oname, odesc = rng.choice(_OPEN)
                add(_tool(oname.format(c=box), odesc.format(c=box),
                          name=_param("string", f"which {box}")), "open", d)
            lname, ldesc = rng.choice(_LIST)
            add({"name": lname.format(n=d), "description": ldesc.format(n=d),
                 "parameters": {"type": "object", "properties": {}, "required": []}}, "list", d)
            pattern = rng.choice(_ACT)
            for verb, _, extra in spec["actions"]:
                params = {"name": _param("string", f"the {d}'s name")}
                if extra:
                    kind = "integer" if extra in ("stars", "level", "grams") else "string"
                    params[extra] = _param(kind, f"the {extra}")
                add(_tool(pattern.format(v=verb, n=d),
                          f"{verb.replace('_', ' ').capitalize()} the {d}.", **params), "direct", d, verb)
            for name in rng.sample(TITLE, 4):
                homes[(d, name)] = rng.choice(boxes[d]) if box else ""
            continue
        spec = DOMAINS[d]
        fname, fdesc = rng.choice(_FIND)
        add(_tool(fname.format(n=d), fdesc.format(n=d), name=_param("string", f"the {d}'s name")),
            "find", d)
        gname, gdesc = rng.choice(_GET)
        key = _param("string", f"identifier of the {d}")
        add(_tool(gname.format(n=d), gdesc.format(n=d, a=spec["attr"]), **{f"{d}_id": key}), "get", d)
        pattern = rng.choice(_ACT)
        for verb, _, extra in spec["actions"]:
            params = {f"{d}_id": key}
            if extra:
                kind = "integer" if extra in ("limit", "quantity", "liters") else "string"
                params[extra] = _param(kind, f"the {extra}")
            add(_tool(pattern.format(v=verb, n=d),
                      f"{verb.replace('_', ' ').capitalize()} the {d}.", **params), "act", d, verb)
        for name in rng.sample(TITLE, 3):
            attr = (f"{rng.choice(FIRST).lower()}@mail.com" if spec["attr"] == "email"
                    else f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                    if spec["attr"] == "date" else rng.randint(10, 9999))
            prefix = d[:3].upper()
            entities[(d, name)] = {"id": f"{prefix}-{rng.randint(1000, 9999)}", "attr": attr,
                                   "known": False}
    sname, sdesc, who, body = rng.choice(_SEND)
    add(_tool(sname, sdesc, **{who: _param("string", "who receives it"),
                               body: _param("string", "what to say")}), "send")
    if needs_login:
        lname, ldesc = rng.choice(_LOGIN)
        add(_tool(lname, ldesc, user=_param("string", "the user's login name")), "login")
    # distractors: tools that are offered and never needed
    for d in rng.sample([x for x in domains if x not in chosen],
                        min(rng.choice([0, 1, 2, 3, 4]), len(domains) - len(chosen))):
        source = DOMAINS.get(d) or DIRECT[d]
        pattern = rng.choice(_ACT)
        for verb, _, _ in source["actions"]:
            name = pattern.format(v=verb, n=d)
            if name not in meta:
                add(_tool(name, f"{verb.replace('_', ' ').capitalize()} the {d}.",
                          name=_param("string", f"the {d}'s name")), "distractor", d, verb)
    rng.shuffle(tools)

    turns, goals, previous, said = [], [], None, []
    for t in range(rng.choice([1, 1, 2, 3])):
        batch, phrases = [], []
        for _ in range(rng.choice([1, 1, 2, 3] if t == 0 else [1, 1, 2])):
            follow = previous is not None and rng.random() < 0.6
            if follow:
                d, name = previous
            else:
                d = rng.choice(chosen)
                name = rng.choice([n for k, n in (homes if d in DIRECT else entities) if k == d])
            if d in DIRECT:
                verb, _, extra = rng.choice(DIRECT[d]["actions"])
                box = homes[(d, name)]
                goal = Goal("act", d, name, verb, _value(rng, extra) if extra else None, box=box)
                if goal in [g for gs in goals for g in gs] + batch:
                    continue
                ref = (rng.choice(["it", f"that {d}", f"the same {d}"]) if follow
                       else rng.choice([f"the {d} {name}", f"{d} {name}", f"the {name} {d}"]))
                phrase = _phrase(rng, goal, ref)
                if box and not follow:
                    phrase += rng.choice([f" in {box}", f" (it is in {box})", f" from my {box}"])
                batch.append(goal)
                phrases.append(phrase)
                previous = (d, name)
                continue
            kind = rng.choice(["act", "act", "act", "read", "tell"])
            goal = Goal(kind, d, name)
            if kind == "act":
                verb, _, extra = rng.choice(DOMAINS[d]["actions"])
                goal = Goal(kind, d, name, verb, _value(rng, extra) if extra else None)
            elif kind == "tell":
                goal = Goal(kind, d, name, person=rng.choice(FIRST))
            done = [g for gs in goals for g in gs] + batch
            if goal in done:
                continue
            ref = (rng.choice(["it", f"that {d}", f"the same {d}"]) if follow
                   else rng.choice([f"the {d} {name}", f"{d} {name}", f"the {name} {d}"]))
            batch.append(goal)
            phrases.append(_phrase(rng, goal, ref))
            previous = (d, name)
        if not batch:
            continue
        text = phrases[0]
        for p in phrases[1:]:
            text += rng.choice([", then ", " and ", ". Also ", ", and after that "]) + p
        story = rng.choice(_STORY)
        text = story + rng.choice(["", "Please ", "Can you ", "I need you to "]) + text + rng.choice(_WHY)
        if t == 0 and needs_login:
            text += rng.choice([f". My login is {user}.", f" (user {user})", f". Sign in as {user}."])
        turns.append(text[0].upper() + text[1:])
        goals.append(batch)
        said.append(list(phrases))
    return Episode(tools=tools, turns=turns, goals=goals, meta=meta, entities=entities,
                   needs_login=needs_login, user=user, boxes=boxes, homes=homes, phrases=said)
