"""Small invented worlds in which one step needs another: code plans the steps, runs them and knows
every value; local Dory names the things and words what the person types. The message says the goal,
never the steps on the way: those follow from what the tools say they need and what they bring.

    python -m training.step.worlds --out FILE --hours 2 --server URL --avoid TEST...

Shapes: an id has to be found first; a place has to be opened first, also when that is only learnt
from the failure; a login first; two codes to look up; several things at once; what a step brought
is handed on; a later turn that points back; a value that only the person can give, and the turn
that gives it; nothing to do. No tool has the name of a benchmark's.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

from organ.graph import step_head
from training.step.open_data import barred
from training.step.rows import Did, Turn, goes_back
from training.understand import gaps_data as g
from training.understand.meaning_data import STYLES, plain

TOPICS = """beekeeping|a pottery studio|a theatre's costumes|a mountain hut|a seed bank|a lighthouse museum|an observatory|a cheese cellar|a puppet workshop|
a ferry line|an orchard|a film archive|a climbing gym|a bakery's orders|a marina|a dog school|a quilting circle|a fossil collection|a radio station|a language school|
an allotment garden|a bike repair shop|a choir|a wedding planner|a printing press|a tea house|a wool mill|an escape room|a planetarium|a blood lab|a stamp collection|
a chess club|a rowing club|a vineyard|a skate park|a map library|a perfume maker|a clock repairer|an aquarium|a toy library|a stables|a glass workshop|a youth hostel|
a news desk|a recording studio|a food bank|a tailor|a sauna|a kite festival|a fire station|a sculpture park|a comic shop|a bus depot|a dance school|a tool library|
a pharmacy's stock|a ski rental|a snake house|a poster gallery|a coffee roastery|a law office's cases|a call centre|a parcel depot|a dental practice|a wind farm|
a book club|a scout group|a pet hotel|a car wash|a data centre's machines|a translation bureau|a flower market|a model railway|a night shift rota|a swimming pool|
a recipe box|an insurance office|a tournament|a drone fleet|a server room|a balcony garden|a gym's lockers|a tax adviser|a city's benches|a brewery's tanks""".replace("\n", "").split("|")
HELD = set(TOPICS[::9])         # the exam's: no thing, tool or word of theirs is trained on
SHAPES = ("find", "find", "find_set", "open", "open", "open_fail", "login", "codes", "several", "hand_on", "back", "point", "point", "point", "back_named", "back_named", "back_named", "back_open", "sum_times", "sum_times", "sum_two", "sum_left", "ask", "late", "late", "nothing", "chat")


ONLY: set[str] = set()         # --only: these shapes and no others
TRIES = 3                       # a turn nobody worded right is asked for again


def ask_json(prompt: str, tokens: int = 420) -> dict:
    said = g.chat("You invent realistic everyday data, in plain English. You answer with one JSON object only.", prompt, temperature=1.0, tokens=tokens)
    found = re.search(r"\{.*\}", said, re.S)
    try:
        got = json.loads(found.group()) if found else {}
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def domain(topic: str, seed: int) -> dict:
    d = ask_json(f"An app for {topic}. Think of one sort of thing it keeps and the sort of place those things are kept in. Give: "
                 '{"thing": one lowercase noun, "place": one lowercase noun, "names": [8 different names such things have, 1 to 3 words], "places": [4 names of such places, 1 to 3 words], '
                 '"detail": one lowercase noun for a fact about a thing, "details": [8 short values of it], "setting": one lowercase noun for something a person can set on a thing, '
                 '"settings": [6 short values of it], "acts": [4 single lowercase verbs, plain form, for what people do to such a thing]}. All on one line.', 600)
    one = re.compile(r"[a-z]{3,14}")
    for k in ("thing", "place", "detail", "setting"):           # of "warm coat" the coat
        last = re.findall(r"[a-z]+", str(d.get(k, "")).lower())
        d[k] = last[-1] if last and one.fullmatch(last[-1]) else ""
    for k in ("names", "places", "details", "settings", "acts"):
        d[k] = [str(x).strip() for x in d[k]] if isinstance(d.get(k), list) else []
        d[k] = [x for x in dict.fromkeys(d[k]) if 0 < len(x) <= 32 and x.isascii()]
        # a name that stands inside another cannot be told apart in a message
        d[k] = [x for x in d[k] if not any(x != y and x.lower() in y.lower() for y in d[k])]
    d["acts"] = [a.lower() for a in d["acts"] if one.fullmatch(a.lower()) and not re.search(r"(?:ing|ed)$", a.lower())]
    nouns = {d[k] for k in ("thing", "place", "detail", "setting")}
    if "" in nouns or len(nouns) < 4 or any(len(d[k]) < n for k, n in (("names", 4), ("places", 3), ("details", 4), ("settings", 3), ("acts", 2))):
        return {}
    if nouns & {x.lower() for k in ("names", "places", "settings") for x in d[k]}:
        return {}
    return {**d, "topic": topic, "seed": seed}


class World:
    def __init__(self, d: dict, rng: random.Random) -> None:
        self.d, self.rng = d, rng
        self.camel, t, p = rng.random() < 0.25, d["thing"], d["place"]
        self.id = rng.choice(["%s_id" % t, "%s_id" % t, "id", "%s_number" % t, "%s_ref" % t])
        self.brings = rng.choice([self.id, self.id, "id", "%s_id" % t])
        number = rng.random() < 0.4
        self.ids = {n: rng.randint(100, 99999) if number else "%s%d" % (rng.choice([t[:2].upper() + "-", t[0], "", "x"]) or "k", rng.randint(100, 9999)) for n in d["names"]}
        self.codes = {n: "".join(rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 3)) if rng.random() < .7 else "%s%d" % (p[0].upper(), rng.randint(10, 99)) for n in d["places"]}
        self.idtype = "integer" if number else "string"
        self.facts = {n: rng.choice(d["details"]) for n in d["names"]}
        self.tools: list[dict] = []

    def name(self, *words: str) -> str:
        return words[0] + "".join(w.capitalize() for w in words[1:]) if self.camel else "_".join(words)

    def tool(self, words: tuple[str, ...], about: str, params: dict[str, tuple[str, str]], optional: tuple[str, ...] = ()) -> str:
        name = self.name(*words)
        if all(t["name"] != name for t in self.tools):
            self.tools.append({"name": name, "description": about, "parameters": {"type": "object", "properties": {
                p: {"type": kind, "description": said} for p, (kind, said) in params.items()}, "required": [p for p in params if p not in optional]}})
        return name

    def find(self) -> str:
        t, r = self.d["thing"], self.rng
        self.key = getattr(self, "key", None) or r.choice(["name", "query", "%s_name" % t, "title"])
        return self.tool((r.choice(["find", "search", "get", "lookup"]), t), r.choice([
            f"Look up one {t} by its name. Gives its {self.brings.replace('_', ' ')} and {self.d['detail']}.", f"Finds a {t} and returns what is known of it, with its {self.brings.replace('_', ' ')}.",
            f"Get the record of a {t}."]), {self.key: ("string", r.choice(["", f"Name of the {t}", "What to look for"]))})

    def found(self, name: str) -> dict:
        got = {self.brings: self.ids[name], "name": name, self.d["detail"]: self.facts[name]}
        return self.rng.choice([got, got, {"result": got}, {self.d["thing"] + "s": [got]}])

    def act(self, verb: str, by_name: bool = False, extra: bool = False, code: bool = False, needs: str = "") -> str:
        t, r = self.d["thing"], self.rng
        params = {("name" if by_name else self.id): ("string", f"Name of the {t}") if by_name else (self.idtype, r.choice(["", f"The {t}'s id", f"Which {t}, by its id"]))}
        if extra:
            params[self.d["setting"]] = ("string", r.choice(["", f"The new {self.d['setting']}", f"{self.d['setting'].capitalize()} to use"]))
        about = r.choice([f"{verb.capitalize()} a {t}.", f"{verb.capitalize()} one {t}, given by its {'name' if by_name else 'id'}.", f"Use this to {verb} a {t}."])
        return self.tool((verb, t), about + (" " + needs if needs else ""), params)

    def spare(self) -> None:
        """Tools that look like the right ones and are not wanted."""
        t, p, d, r = self.d["thing"], self.d["place"], self.d, self.rng
        for verb in r.sample(d["acts"], min(len(d["acts"]), r.randint(1, 3))):
            self.act(verb, by_name=r.random() < .3)
        for words, about, params in r.sample([
                (("list", p + "s"), f"All {p}s there are.", {}), (("add", t), f"Add a new {t}.", {"name": ("string", ""), d["detail"]: ("string", "")}),
                (("rename", p), f"Give a {p} another name.", {"name": ("string", ""), "new_name": ("string", "")}), (("count", t + "s"), f"How many {t}s a {p} holds.", {p: ("string", "")}),
                (("export", "report"), "Write everything to a file.", {"format": ("string", "")}), (("close", p), f"Close the {p} that is open.", {})], r.randint(1, 4)):
            self.tool(words, about, params)
        r.shuffle(self.tools)


def play(d: dict, shape: str, rng: random.Random) -> tuple[World, list[tuple[Turn, str, list[str], list[str]]]] | None:
    """The world and its turns: (the steps, the goal in plain words, what must be said, what must not)."""
    w = World(d, rng)
    names, verbs = rng.sample(d["names"], 3), rng.sample(d["acts"], min(3, len(d["acts"])))
    a, b, verb, t, p = names[0], names[1], verbs[0], d["thing"], d["place"]
    value, place = rng.choice(d["settings"]), rng.choice(d["places"])
    hidden = [str(w.ids[n]) for n in names]
    out: list = []

    def goal(steps, words, said, not_said=(), **end):
        out.append((Turn("", steps, **end), words, said, [*hidden, *not_said]))

    def find_then(verb, name, **extra):
        return [Did(w.find(), {w.key: name}, w.found(name)), Did(w.act(verb, extra=bool(extra)), {w.id: w.ids[name], **extra}, {"ok": True})]
    if shape == "find":
        goal(find_then(verb, a), f"wants to {verb} the {t} {a}", [a])
    elif shape == "find_set":
        goal(find_then(verb, a, **{d["setting"]: value}), f"wants to {verb} the {t} {a}, with the {d['setting']} {value}", [a, value])
    elif shape in ("open", "open_fail", "back_open"):
        need = rng.choice([f"Works only on {t}s of the {p} that is open.", f"The right {p} has to be open first.", f"Acts inside the current {p}."])
        act = w.act(verb, by_name=True, needs="" if shape == "open_fail" else need)
        door = w.tool((rng.choice(["open", "enter", "select"]), p), rng.choice([f"Open a {p}; what is in it can then be used.", f"Make a {p} the current one."]), {p: ("string", "")})
        opened, done = Did(door, {p: place}, {"current": place}), Did(act, {"name": a}, {"ok": True})
        failed = [Did(act, {"name": a}, {"error": rng.choice([f"no {p} is open", f"{t} not found in the current {p}", f"open the {p} first"])}, failed=True)] if shape == "open_fail" else []
        goal([*failed, opened, done], f"wants to {verb} the {t} {a}, which is in the {p} {place}", [a, place])
        if shape == "back_open":
            again = verbs[-1]
            goal([Did(w.act(again, by_name=True, needs=need), {"name": b}, {"ok": True})], f"now wants to {again} the {t} {b}, in the same {p}, and does not name the {p}", [b], [place])
    elif shape == "login":
        who, word = rng.choice(["mila", "tomas", "ines.k", "rob77", "ada_w", "yusuf"]), "%s%d" % (rng.choice(["maple", "Tiger", "blueDoor", "kettle!", "Sun-"]), rng.randint(10, 999))
        token = "%08x" % rng.getrandbits(32)
        sign = w.tool((rng.choice(["login", "sign_in", "authenticate"]),), "Start a session. Gives the token other tools ask for.", {"user": ("string", ""), "password": ("string", "")})
        act = w.act(verb, by_name=True)
        next(x for x in w.tools if x["name"] == act)["parameters"]["properties"]["token"] = {"type": "string", "description": "Token of the session"}
        next(x for x in w.tools if x["name"] == act)["parameters"]["required"].append("token")
        goal([Did(sign, {"user": who, "password": word}, {"token": token}), Did(act, {"name": a, "token": token}, {"ok": True})],
             f"wants to {verb} the {t} {a}, and gives the user name {who} and the password {word}", [a, who, word], [token])
    elif shape == "codes":
        x, y = rng.sample(d["places"], 2)
        code = w.tool((rng.choice(["get", "lookup"]), p, "code"), f"The short code of a {p}, by its name.", {p: ("string", "")})
        send = w.tool((rng.choice(["move", "send", "transfer"]), t), f"Bring a {t} from one {p} to another.", {"name": ("string", ""), "from_code": ("string", f"Code of the {p} it is in"), "to_code": ("string", f"Code of the {p} it goes to")})
        goal([Did(code, {p: x}), Did(code, {p: y}, {"code": w.codes[y]}), Did(send, {"name": a, "from_code": w.codes[x], "to_code": w.codes[y]}, {"ok": True})],
             f"wants the {t} {a} brought from the {p} {x} to the {p} {y}", [a, x, y], [w.codes[x], w.codes[y]])
        out[0][0].steps[0].back = {"code": w.codes[x]}
        out[0][0].steps[0].together = True
    elif shape == "several":
        act, other = w.act(verb, by_name=True), w.act(verbs[-1], by_name=True)
        goal([Did(act, {"name": a}), Did(other, {"name": b}, {"ok": True})], f"wants two things: to {verb} the {t} {a}, and to {verbs[-1]} the {t} {b}, in this order", [a, b])
        out[0][0].steps[0].back = {"ok": True}
        out[0][0].steps[0].together = True
    elif shape == "hand_on":
        who = rng.choice(["Mila", "Tomas", "Ines", "Rob", "Ada", "Yusuf"])
        tell = w.tool((rng.choice(["tell", "notify", "message"]), rng.choice(["person", "colleague", "member"])), "Send somebody a short text.", {"to": ("string", ""), "text": ("string", "What it says")})
        goal([Did(w.find(), {w.key: a}, w.found(a)), Did(tell, {"to": who, "text": w.facts[a]}, {"sent": True})], f"asks the assistant to tell another person, {who}, what the {d['detail']} of the {t} {a} is, and does not know it", [a, who], [w.facts[a]])
    elif shape == "back":
        goal([Did(w.find(), {w.key: a}, w.found(a))], f"wants to know the {d['detail']} of the {t} {a}", [a])
        extra = {d["setting"]: value} if rng.random() < .5 else {}
        goal([Did(w.act(verb, extra=bool(extra)), {w.id: w.ids[a], **extra}, {"ok": True})], f"having seen that, now wants to {verb} it" + (f", with the {d['setting']} {value}" if extra else "") + ". They point back to it and never write its name", [value] if extra else [], [a])
    elif shape == "point":
        point(w, goal, rng)
    elif shape == "back_named":     # found long ago, and named again: what is known is not looked up twice
        goal([Did(w.find(), {w.key: a}, w.found(a))], f"wants to know the {d['detail']} of the {t} {a}", [a])
        goal([Did(w.act(verb), {w.id: w.ids[a]}, {"ok": True})], f"wants to {verb} the {t} {a}", [a])
    elif shape in ("sum_times", "sum_two", "sum_left"):     # the number asked for stands nowhere
        what = rng.choice(["price", "cost", "fee", "rate"]) if shape == "sum_times" else rng.choice(["amount", "total", "weight", "length", "score", "balance"])
        x, y = rng.choice([rng.randint(2, 400), round(rng.uniform(1, 90), 2)]), rng.randint(5, 300)
        w.facts, d = {a: x, b: y}, {**d, "detail": what}
        w.d = d
        about = {"sum_times": ("pay", f"Pay for {t}s.", "amount", "The whole amount to pay"), "sum_two": ("book", f"Write a total of {t}s into the books.", "total", f"Both {what}s together"),
                 "sum_left": ("order", f"Order what is still wanting of a {t}.", "missing_" + what, "How much more is needed")}[shape]
        pay = w.tool((about[0], rng.choice([t + "s", "stock", "bill"])), about[1], {**({} if shape == "sum_two" else {"name": ("string", "")}), about[2]: ("number", about[3])})
        first = Did(w.find(), {w.key: a}, w.found(a))
        many, full = rng.randint(2, 12), int(x) + rng.randint(3, 200)
        if shape == "sum_times":
            goal([first, Did(pay, {"name": a, about[2]: step_head.work("product", x, many)}, {"ok": True}, sums={about[2]: ("product", x, many)})], f"wants to pay for {many} of the {t} {a}, and does not know the {what}", [a, str(many)], [str(x)])
        elif shape == "sum_two":
            goal([first, Did(w.find(), {w.key: b}, w.found(b)), Did(pay, {about[2]: step_head.work("sum", x, y)}, {"ok": True}, sums={about[2]: ("sum", x, y)})], f"wants the {what} of the {t} {a} and the {what} of the {t} {b} booked together in the books as one total", [a, b], [str(x)])
        else:
            goal([first, Did(pay, {"name": a, about[2]: step_head.work("difference", full, x)}, {"ok": True}, sums={about[2]: ("difference", full, x)})], f"wants as much of the {t} {a} ordered as is still needed to have a {what} of {full} in all", [a, str(full)], [str(x)])
    elif shape in ("ask", "late"):
        act = w.act(verb, by_name=True, extra=True)
        goal([], f"wants to {verb} the {t} {a} and forgets to say which {d['setting']}", [a], [*d["settings"], d["setting"]], end="ask", lacks=(act, (d["setting"],)))
        if shape == "late":
            goal([Did(act, {"name": a, d["setting"]: value}, {"ok": True})], f"was asked which {d['setting']}, and answers just that: {value}", [value], [a])
    elif shape == "nothing":
        w.find()
        goal([], "wants something no app like this can do: " + rng.choice(["a joke", "a poem", "tomorrow's weather", "help with homework", "a phone call to a relative", "their shoes tied", "a film to watch tonight"]), [])
    else:
        goal(find_then(verb, a), f"wants to {verb} the {t} {a}", [a])
        goal([], rng.choice(["says thanks in passing", "says that is all for now", "remarks that it went well", "says they will think about the rest"]) + ", and asks for nothing", [])
    w.spare()
    return w, out


def point(w: World, goal, rng: random.Random) -> None:
    """Two to four things come up, then a request that points at one of them. Drawn apart from each
    other: which one is meant, how it is pointed at, and what is wanted of it."""
    d, t = w.d, w.d["thing"]
    names = rng.sample(d["names"], rng.randint(2, 4))
    for n, fact in zip(names, rng.sample(d["details"], 4)):
        w.facts[n] = fact
    given = {}
    verb = rng.choice(d["acts"])
    setter = w.act("set_" + d["setting"], by_name=True, extra=True)
    put = lambda n, v: Did(setter, {"name": n, d["setting"]: v}, {"ok": True})
    at_once = len(names) == 2 and rng.random() < 0.6
    if at_once:
        both = [Did(w.find(), {w.key: n}, w.found(n)) for n in names]
        both[0].together = True
        goal(both, f"wants to know the {d['detail']} of the {t} {names[0]} and of the {t} {names[1]}", names)
    else:
        for n in names:
            if rng.random() < 0.35:
                given[n] = rng.choice(d["settings"])
                goal([Did(w.find(), {w.key: n}, w.found(n)), put(n, given[n])], f"wants to know the {d['detail']} of the {t} {n}, and to have its {d['setting']} made {given[n]}", [n, given[n]])
            else:
                goal([Did(w.find(), {w.key: n}, w.found(n))], f"wants to know the {d['detail']} of the {t} {n}", [n])
    how = rng.choice(["fact", "fact", "order"] if at_once else ["last", "first", "fact", "fact"])
    meant = names[-1] if how == "last" else names[0] if how == "first" else rng.choice(names)
    said, words = [], {"last": f"the {t} they asked about last, without its name", "first": f"the {t} they asked about first of all, calling it that and not by its name"}.get(how, "")
    if how == "fact":
        said, words = [w.facts[meant]], f"the {t} whose {d['detail']} is {w.facts[meant]}, and does not write its name"
    elif how == "order":
        place = "first" if meant == names[0] else "second"
        said, words = [place], f"the {place} one of the two, and does not write its name"
    want = rng.choice(["act", "act", "set", "like"])
    others = [n for n in d["names"] if n not in names]
    if want == "like" and given and others:         # the value stands in an earlier turn, the thing is new
        source, other = rng.choice(sorted(given)), rng.choice(others)
        goal([put(other, given[source])], f"wants the {t} {other} to get the same {d['setting']} as the {t} {source} got before, and does not write which {d['setting']} that is", [other, source], [given[source]])
    elif want == "set":
        new = rng.choice([v for v in d["settings"] if v not in given.values()])
        goal([put(meant, new)], f"wants the {d['setting']} made {new} for {words}", [*said, new], names)
    else:
        goal([Did(w.act(verb), {w.id: w.ids[meant]}, {"ok": True})], f"wants to {verb} {words}", said, names)


def means(text: str, goal: str, acts: list[str], before: list[str], known: list[str] = ()) -> bool:
    """Do the words say the goal? The act stands in them, in any form of the verb, or a blind reader
    finds the same meaning."""
    if acts and all(re.search(r"(?<!\w)%s" % re.escape(a[:max(3, len(a) - 2)]), text.lower()) for a in acts):
        return True
    if len(acts) > 1:
        return False
    if acts:        # said in other words: a reader who does not know the goal picks the act
        said = g.chat("You answer with one word.", f"Message: \"{text}\"\nWhat does the person want done? Answer with one of: {', '.join(known)}, other.", temperature=0.0, tokens=6)
        return said.strip().strip(".").lower() == acts[0]
    if (told := re.search(r"tell another person, (\w+)", goal)):       # who is told decides it
        said = g.chat("You answer with one word.", f"Message to an assistant: \"{text}\"\nWho should get the information: the writer, or {told.group(1)}? Answer writer or {told.group(1)}.", temperature=0.0, tokens=5)
        return told.group(1).lower() in said.lower()
    if (does := re.search(r"wants to (pay) for|wants .* (booked) together|wants .* (ordered) as is", goal)):
        did = next(x for x in does.groups() if x)       # to be told a number is another wish
        said = g.chat("You answer with one word.", f"Message to an assistant: \"{text}\"\nDoes the person want it {'paid' if did == 'pay' else did} now, or only to be told a number? Answer {'paid' if did == 'pay' else did} or told.", temperature=0.0, tokens=5)
        return not said.strip().lower().startswith("told") and not re.match(r"(?:what|how much|how many)\b", text.lower())
    said = g.chat("You check whether a message says what it should. Answer yes or no only.",
                  ("Earlier the person typed: " + " / ".join(before) + "\n" if before else "") + f"Message: \"{text}\"\nDoes it clearly say that the person {goal}?", temperature=0.0, tokens=3)
    return said.strip().lower().startswith("yes")


def word(d: dict, w: World, turns: list, rng: random.Random, many: int = 4) -> list[list[Turn]]:
    """The same episode in several people's words; one that names what it should not is dropped."""
    styles = [rng.choice(STYLES) for _ in turns]
    worded: list[list[str]] = []
    for (turn, goal, said, hidden), style in zip(turns, styles):
        good: list[str] = []
        for _ in range(TRIES):
            if good:
                break
            got = g.lines(g.chat("You write what a person TYPES TO an assistant, in plain English. One message per line, no numbering, no quotes, never answer.",
                                 f"The assistant can use an app for {d['topic']}. Write {many + 3} very different messages in which the person {goal}. "
                                 f"They say what they want to have done, never how it is done, and nothing about ids, tools or steps. Write them {style}."
                                 + (f" Each message has these exact words in it: {', '.join(said)}." if said else ""), tokens=380))
            for text in dict.fromkeys(got):
                low = text.lower()
                if 3 <= len(text) <= 260 and text.isascii() and not re.search(r"[\[\]{}<>]", text) and all(re.search(r"(?<!\w)%s(?!\w)" % re.escape(s.lower()), low) for s in said) and not any(
                        re.search(r"(?<!\w)%s(?!\w)" % re.escape(h.lower()), low) for h in hidden):
                    flat = " ".join(text.split())
                    runs = [" ".join(flat.lower().split()[k:k + 4]) for k in range(max(0, len(flat.split()) - 3))]
                    acts = [v for v in d["acts"] if re.search(r"\bto %s\b" % v, goal)]
                    if len(set(runs)) == len(runs) and means(flat, goal, acts, [x[0] for x in worded], d["acts"]):
                        good.append(flat)
                if len(good) == many:
                    break
        if not good:
            return []
        worded.append(good)
    out = []
    for i in range(min(many, max(map(len, worded)))):
        out.append([Turn(texts[i % len(texts)], t.steps, t.end, t.lacks) for (t, *_), texts in zip(turns, worded)])
    return out


def make(job: tuple[str, int]) -> list[dict]:
    topic, seed = job
    rng = random.Random(seed)
    d = domain(topic, seed)
    if not d:
        return []
    out = []
    pool = [s for s in SHAPES if not ONLY or s in ONLY]
    for shape in rng.sample(pool, min(len(pool), 17)):
        w, turns = play(d, shape, rng)
        if any(t["name"].lower() in barred() for t in w.tools):
            continue
        for chat in word(d, w, turns, rng):
            out.append({"shape": shape, "topic": topic, "held": topic in HELD, "tools": w.tools, "turns": [asdict(t) for t in chat]})
    return out


HANGS = ("back_open", "late")       # the same place, an answer to what was asked: the turn before, though no value says so


def read(path: Path) -> list[dict]:
    """The rows back as training.step.rows takes them."""
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        turns = [Turn(t["text"], [Did(**{**s, "absent": tuple(s["absent"]), "sums": {k: tuple(v) for k, v in (s.get("sums") or {}).items()}}) for s in t["steps"]], t["end"], (t["lacks"][0], tuple(t["lacks"][1])) if t["lacks"] else None) for t in r["turns"]]
        for i, t in enumerate(turns):       # what a made chat goes back to is known, also when no value shows it
            t.back = tuple(sorted(goes_back(turns, i) | ({i - 1} if i == len(turns) - 1 and i and r["shape"] in HANGS else set())))
        out.append({**r, "turns": turns})
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=2)
    args.add_argument("--workers", type=int, default=3)
    args.add_argument("--jobs", type=int, default=0)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[])
    args.add_argument("--exam", action="store_true", help="only the topics kept from training")
    args.add_argument("--only", nargs="*", default=[])
    a = args.parse_args()
    g.SERVER = a.server
    ONLY.update(a.only)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seed, kept, end = max((r["job"] for r in done), default=0) + 1, len(done), time.time() + 3600 * a.hours
    last = seed + a.jobs if a.jobs else 10 ** 9
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        while time.time() < end and seed < last:
            jobs = [((sorted(HELD) if a.exam else TOPICS)[s % len(HELD if a.exam else TOPICS)], s) for s in range(seed, min(seed + 9, last))]
            seed += len(jobs)
            work = {pool.submit(make, job): job for job in jobs}
            for ready in cf.as_completed(work):
                for r in ready.result():
                    if any(len(plain(t["text"]).split()) > 3 and plain(t["text"]) in tests for t in r["turns"]):
                        continue
                    kept += 1
                    fh.write(json.dumps({**r, "job": work[ready][1]}) + "\n")
                fh.flush()
            print(f"== {time.strftime('%T')} worlds to {seed - 1} kept {kept}", flush=True)


if __name__ == "__main__":
    main()
