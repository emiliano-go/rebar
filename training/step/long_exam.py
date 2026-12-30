"""An exam for the step head in long chats: turns that hang on what was done before, in worlds whose
topics and tools are in no training data. Written on 30 Dec 2026, before the data of the next step
head was made and before the graph was changed for it. Sealed after it is written; run once a head.

    python -m training.step.long_exam make FILE EACH SEED      (EACH rows of every shape)
    python -m training.step.long_exam run FILE MODEL           counts only

A request stays only when a reader who does not know the answer picks the same thing and the same act
twice, from all there are. `run` plays every turn alone (0) and with 128 turns of other chats."""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from organ.graph import links
from organ.graph.turn_graph import TurnGraph
from training.step import worlds
from training.step.rows import Did, Turn, _node, goes_back
from training.understand import gaps_data as g

TOPICS = """a violin maker|a butterfly house|a model railway club|a rooftop farm|a canal boat company|a costume jewellery stall|a cave rescue team|a pinball arcade|a mushroom farm|a book bindery|
a falconry centre|a chocolate workshop|a village museum|a drone racing league|a coral nursery|a street food market|a mosaic studio|a sled dog kennel|a tram museum|a herb pharmacy|
a barn theatre|a wood carving school|a tide pool lab|a neon sign shop|a carousel park|a saddle maker|a ski patrol|a bonsai nursery|a letterpress shop|a hot air balloon crew|
a goat dairy|a chess set workshop|a lantern festival|a gemstone cutter|a parcel locker service|a repair cafe|a bell foundry|a swim school|a silent film cinema|a hedge maze""".replace("\n", "").split("|")
g.SERVER = "http://127.0.0.1:8080/v1/chat/completions"
PEOPLE = ("Oskar", "Priya", "Leith", "Noor", "Bruno", "Hana", "Silas", "Wanda")
SHAPES = ("it", "far_named", "other_one", "described", "newest", "still_open", "closed_again", "two_sources", "same_again", "corrected", "lacks", "new_subject", "first_seen", "nothing")
HANGS = {"still_open": {0}, "closed_again": {1}}      # a state another turn left, though no value of it is asked for
BARE = ("it", "other_one", "described", "same_again", "corrected", "two_sources")      # the request only points: nothing stands between it and its past


class Service(worlds.World):
    """Tools of another build than those the head learns from: one thing is shown, listed, set, handed over."""

    def show(self):
        t = self.d["thing"]
        return self.tool(("show", t), f"Card of one {t}: number, {self.d['detail']}, {self.d['setting']}.", {"called": ("string", f"What the {t} is called")})

    def card(self, n):
        return {"card": {"no": self.ids[n], "called": n, self.d["detail"]: self.facts[n]}}

    def do(self, verb):
        t = self.d["thing"]
        return self.tool((t, verb), f"{verb.capitalize()} the {t} with this number.", {t + "_no": (self.idtype, f"Number on the {t}'s card")})

    def put(self):
        t, s = self.d["thing"], self.d["setting"]
        return self.tool(("change", s), f"Give a {t} another {s}.", {"called": ("string", f"What the {t} is called"), s: ("string", f"The {s} it gets")})


def play(d, shape, rng):
    w = Service(d, rng)
    a, b, c, e = rng.sample(d["names"], 4)
    v1, v2 = rng.sample(d["acts"], 2)
    s1, s2 = rng.sample(d["settings"], 2)
    p1, p2 = rng.sample(d["places"], 2)
    t, p, s, k, no = d["thing"], d["place"], d["setting"], d["detail"], d["thing"] + "_no"
    for n, fact in zip((a, b, c, e), rng.sample(d["details"], 4)):
        w.facts[n] = fact
    ids, out, ok = [str(x) for x in w.ids.values()], [], {"ok": True}
    say = lambda steps, words, said=(), hide=(), **end: out.append((Turn("", steps, **end), words, list(said), [*ids, *hide]))
    look = lambda n: Did(w.show(), {"called": n}, w.card(n))
    see = lambda n: say([look(n)], f"wants to know the {k} of the {t} {n}", [n])
    act = lambda v, n: Did(w.do(v), {no: w.ids[n]}, ok)
    if shape == "it":
        see(a); say([act(v1, a)], f"now wants to {v1} it. They point back to the {t} just talked about and never write its name", [], [a])
    elif shape == "far_named":
        see(a); see(b); see(c); say([act(v1, a)], f"wants to {v1} the {t} {a}", [a])
    elif shape == "other_one":
        say([Did(w.show(), {"called": a}, w.card(a), together=True), look(b)], f"wants to know the {k} of both the {t} {a} and the {t} {b}", [a, b])
        say([act(v1, a)], f"wants to {v1} the {t} {a}", [a])
        say([act(v1, b)], f"now wants to {v1} the other one of the two as well, calls it only 'the other one' and writes no name", ["other"], [a, b])
    elif shape == "described":
        rows = [w.card(n)["card"] for n in (a, b, c, e)]
        rng.shuffle(rows)
        say([Did(w.tool((t, "overview"), f"All {t}s with their cards.", {}), {}, {"cards": rows})], f"wants to see all the {t}s there are", [])
        say([act(v1, b)], f"wants to {v1} the one whose {k} is {w.facts[b]}, and does not know what it is called", [w.facts[b]], [a, b, c, e])
    elif shape == "newest":
        old, new = ("%s-%d" % (rng.choice("KRTW"), rng.randint(1000, 9999)) for _ in range(2))
        say([Did(w.tool(("get", "pass"), f"The pass that is valid for a {t} now.", {"called": ("string", "")}), {"called": a}, {"called": a, "pass": old})], f"wants to know the pass for the {t} {a}", [a], [old, new])
        say([Did(w.tool(("renew", "pass"), f"Make a new pass for a {t}; the one before stops working.", {"called": ("string", "")}), {"called": a}, {"called": a, "pass": new})], f"wants a new pass made for the {t} {a}", [a], [old, new])
        say([Did(w.tool((v1, "with", "pass"), f"{v1.capitalize()} a {t}. Needs its valid pass.", {"called": ("string", ""), "pass": ("string", "The valid pass")}), {"called": a, "pass": new}, ok)], f"wants to {v1} the {t} {a}", [a], [old, new, "pass"])
    elif shape in ("still_open", "closed_again"):
        unlock = Did(w.tool(("unlock", p), f"Unlock a {p}. Only one is unlocked at a time.", {p: ("string", "")}), {p: p1}, {"unlocked": p1})
        inside = lambda v, n: Did(w.tool((v, "inside"), f"{v.capitalize()} a {t} in the {p} that is unlocked now.", {"called": ("string", "")}), {"called": n}, ok)
        say([unlock, inside(v1, a)], f"wants to {v1} the {t} {a}, which is in the {p} {p1}", [a, p1])
        shut = w.tool(("lock", p), f"Lock the {p} that is unlocked.", {})
        if shape == "closed_again":
            say([Did(shut, {}, {"unlocked": None})], f"wants the {p} locked again", [])
            say([unlock, inside(v2, b)], f"wants to {v2} the {t} {b}, which is in the {p} {p1}", [b, p1])
        else:
            say([inside(v2, b)], f"wants to {v2} the {t} {b}, which is in the {p} {p1} too", [b, p1])
    elif shape == "two_sources":
        who, num = rng.choice(PEOPLE), rng.randint(200, 990)
        see(a)
        say([Did(w.tool(("who", "is"), "Staff card of a person.", {"person": ("string", "")}), {"person": who}, {"person": who, "staff_no": num})], f"asks for the staff card of {who}", [who])
        say([Did(w.tool(("hand", "over", t), f"Hand a {t} over to a member of staff.", {no: (w.idtype, f"Number on the {t}'s card"), "staff_no": ("integer", "Number on the staff card")}), {no: w.ids[a], "staff_no": num}, ok)],
            f"wants that {t} handed over to that person. They write neither the name of the {t} nor of the person", [], [a, who, str(num)])
    elif shape == "same_again":
        say([Did(w.put(), {"called": a, s: s1}, ok)], f"wants the {s} of the {t} {a} changed to {s1}", [a, s1])
        say([Did(w.put(), {"called": b, s: s1}, ok)], f"wants the very same done to the {t} {b}, and does not say again what that was", [b], [a, s1])
    elif shape == "corrected":
        say([Did(w.put(), {"called": a, s: s1}, ok)], f"wants the {s} of the {t} {a} changed to {s1}", [a, s1])
        say([Did(w.put(), {"called": a, s: s2}, ok)], f"has changed their mind: it should be {s2} instead. They do not write the name of the {t}", [s2], [a])
    elif shape == "lacks":
        see(b); say([], f"wants the {s} of the {t} {a} changed and forgets to say to what", [a], d["settings"], end="ask", lacks=(w.put(), (s,)))
    elif shape == "new_subject":
        see(a); w.do(v1); say([Did(w.put(), {"called": c, s: s2}, ok)], f"wants the {s} of the {t} {c} changed to {s2}", [c, s2], [a])
    elif shape == "first_seen":
        see(a); see(b); say([look(c), act(v1, c)], f"wants to {v1} the {t} {c}", [c])
    else:
        see(a); w.do(v1); say([], "says something friendly in passing, such as thanks, and asks for nothing", [])
    w.show(), w.do(v2), w.put()
    for tool in rng.sample((("count", t + "s"), ("print", "label"), ("empty", "basket")), 2):
        w.tool(tool, " ".join(tool).capitalize() + ".", {})
    rng.shuffle(w.tools)
    return w, out


def clear(d, turns, texts, shape, rng):
    """Does a reader who does not know the answer find the one meant, twice, the choices in another order?"""
    last, before = turns[-1][0], [{"typed": x, "done": [{"did": s.tool, "with": s.args, "got": s.back} for s in t.steps]} for (t, *_), x in zip(turns[:-1], texts)]
    if shape in ("lacks", "nothing"):
        want, wrong = ("forgot to say the new %s" % d["setting"], "wants something done and says all that is needed") if shape == "lacks" else ("asks for nothing", "wants something done")
        choices = [want, wrong]
    else:
        step = last.steps[-1]
        want, choices = None, []
        numbers = {str(s.back["card"]["no"]): s.back["card"]["called"] for t, *_ in turns for s in t.steps if isinstance(s.back, dict) and "card" in s.back}
        numbers |= {str(r["no"]): r["called"] for t, *_ in turns for s in t.steps if isinstance(s.back, dict) and "cards" in s.back for r in s.back["cards"]}
        meant = step.args.get("called") or numbers.get(str(step.args.get(d["thing"] + "_no")))
        extra = " to " + step.args[d["setting"]] if d["setting"] in step.args else ""
        choices = ["%s%s" % (n, extra) for n in rng.sample([x for x in d["names"] if x != meant], 3)] + ["%s%s" % (meant, extra)]
        if extra:
            choices += ["%s to %s" % (meant, next(x for x in d["settings"] if x != step.args[d["setting"]]))]
        want = choices[3]
    if last.steps and d["setting"] not in last.steps[-1].args:       # which act, too
        acts = [*d["acts"], "change its " + d["setting"], "only be told about it"]
        does = next((a for a in d["acts"] if a in last.steps[-1].tool.lower()), None)
        said = g.chat("You answer with one number.", "A person types to an app: \"%s\"\nWhat is to be done with the %s?\n%s\nAnswer with the number only." % (
            texts[-1], d["thing"], "\n".join("%d. %s" % (i + 1, x) for i, x in enumerate(acts))), temperature=0.0, tokens=4)
        if does and said.strip().strip(".") != str(acts.index(does) + 1):
            return False
    for _ in range(2):
        rng.shuffle(choices)
        said = g.chat("You read a chat with an app and answer with one number.", "What was done so far:\n%s\n\nNow the person types: \"%s\"\n\nWhat do they mean?\n%s\n%d. it cannot be told\n\nAnswer with the number only." % (
            json.dumps(before)[:3000], texts[-1], "\n".join("%d. %s" % (i + 1, x) for i, x in enumerate(choices)), len(choices) + 1), temperature=0.0, tokens=4)
        if said.strip().strip(".") != str(choices.index(want) + 1):
            return False
    return True


def one(job):
    shape, seed, n = job
    rng = random.Random(seed * 1000 + n)
    for _ in range(6):
        d = worlds.domain(rng.choice(TOPICS), seed)
        if not d or len(d["acts"]) < 2 or len(set(d["details"])) < 4 or len(set(d["settings"])) < 3 or len(d["places"]) < 2:
            continue
        w, turns = play(d, shape, rng)
        chats = worlds.word(d, w, turns, rng, many=1)
        if chats and clear(d, turns, [t.text for t in chats[0]], shape, rng):
            return {"shape": shape, "topic": d["topic"], "held": True, "job": n, "tools": w.tools, "turns": [asdict(t) for t in chats[0]]}
    return None


def make(file, each, seed):
    jobs, tried, have = [(s, seed, i * len(SHAPES) + j) for i in range(each) for j, s in enumerate(SHAPES)], Counter(), Counter()
    with open(file, "w") as out, cf.ThreadPoolExecutor(3) as pool:
        for job, row in zip(jobs, pool.map(one, jobs)):
            tried[job[0]] += 1
            if row:
                have[job[0]] += 1
                out.write(json.dumps(row) + "\n")
                out.flush()
            if sum(tried.values()) % 14 == 0:
                print(time.strftime("%T"), sum(have.values()), "of", sum(tried.values()), flush=True)
    print("== DONE", {s: "%d/%d" % (have[s], tried[s]) for s in SHAPES}, flush=True)


def asked(turns):
    """The graph as it stands when the last turn comes in."""
    g = TurnGraph()
    for at, t in enumerate(turns):
        q = _node(g, at, "request", {"text": t.text, "needs": "", "required": True})
        for d in t.steps if at < len(turns) - 1 else ():
            c = _node(g, at, "call", {"tool": d.tool, "args": d.args}, q)
            _node(g, at, "miss" if d.failed else "evidence", {"value": d.back, "status": "failed" if d.failed else "done"}, q, (c,))
    return g


def run(file, model):
    from model import rust_encoder
    from organ.graph.step_head import StepHead
    from training.step.exam import turn_right
    rust_encoder.ONNX_ROOT = Path(model) / "onnx"
    head, rows = StepHead(Path(model) / "models" / "step"), worlds.read(Path(file))
    right, every, same, ms = Counter(), Counter(), 0, {0: [], 128: []}
    linked = Counter()          # retrieval alone: every turn needed is found; nothing else is brought
    for i, r in enumerate(rows):
        rng, got = random.Random(i), {}
        pool = [t for o in rows if o["topic"] != r["topic"] for t in o["turns"][:-1]]
        for depth in (0, 128):
            more = rng.choices(pool, k=depth)
            turns = [*more, *r["turns"]] if r["shape"] in BARE else [*r["turns"][:-1], *more, r["turns"][-1]]
            last = len(turns) - 1
            need = {last - (len(r["turns"]) - 1 - i) if r["shape"] in BARE else i for i in goes_back(r["turns"], len(r["turns"]) - 1) | HANGS.get(r["shape"], set())}
            brought = links.linked(asked(turns), r["tools"], head.link)
            linked["need", depth] += bool(need)
            linked["found", depth] += bool(need) and need <= brought
            linked["exact", depth] += need == brought
            at = time.perf_counter()
            got[depth] = turn_right(head, r["tools"], turns, len(turns) - 1, Counter())
            ms[depth].append(1000 * (time.perf_counter() - at))
            right[r["shape"], depth] += got[depth]
            linked["found, turn wrong", depth] += need <= brought and not got[depth]
            linked["not found, turn wrong", depth] += not need <= brought and not got[depth]
        every[r["shape"]] += 1
        same += got[0] == got[128]
    n = len(rows)
    print("RIGHT at 0 turns %d of %d, at 128 turns %d of %d; the same at both %d of %d" % (sum(v for (s, d), v in right.items() if d == 0), n, sum(v for (s, d), v in right.items() if d == 128), n, same, n))
    for d in ms:
        print("RETRIEVAL at %d turns: all that is needed found in %d of %d; exactly that and no more in %d of %d; wrong turns that are retrieval's %d, another organ's %d" % (
            d, linked["found", d], linked["need", d], linked["exact", d], n, linked["not found, turn wrong", d], linked["found, turn wrong", d]))
    for d in ms:
        print("ms a turn at %d: middle %d, slowest tenth %d" % (d, sorted(ms[d])[n // 2], sorted(ms[d])[int(n * .9)]))
    for s in every:
        print("  %-13s %d and %d of %d" % (s, right[s, 0], right[s, 128], every[s]))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        run(*sys.argv[2:])
