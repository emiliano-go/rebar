"""The big loop: build the turn graph until the request is fulfilled.

The request is read as parts (organ/graph/plan.parts), each a request node. A part is offered to the
moves in order, and what a move returns is committed to the graph. Then the decision head answers one
question, "did we fulfil the request?": finish, not yet (continue, or repair: revert that result and
try another move), ask (clarify) or give up (abstain). Code refuses a finish while a request is open.
A figure found by one organ feeds the part that points back at it.

What a move writes is staged with the turn, so the head may roll it back and try another. The rules
cannot judge a write, so under them a move that can change something runs only while no other move
has claimed the part, only for a request of one part, and whatever it returns ends the turn.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from core_py import attest, observe
from core_py.voice_lines import say
from organ.graph import chat_graph, context, elsewhere, followup, plan, reading, rules
from organ.graph.heads import Decision, DecisionHead, GraphView, HeadError, check_decision
from organ.graph.rules import MAX_MOVES
from organ.graph.turn_graph import TurnGraph

CANNOT = say(None, "loop.cannot")
STATUSES = ("done", "missing", "ambiguous", "failed")      # what every move reports, or None
_NUMBER = re.compile(r"(?<![\w.,])[€$£]?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])[€$£]?\s?\d+(?:\.\d+)?")


@dataclass
class Obs:
    """What a move saw. status: done | missing | ambiguous | failed."""
    status: str
    text: str
    value: str = ""                     # the figure a later part may point back at
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError("unknown result status %r" % self.status)


@dataclass
class Move:
    name: str
    run: Callable[[str, "State"], "Obs | None"]     # None: not this organ's
    writes: Callable[[str], bool] = lambda _part: False
    # taken before the move runs; calling what it returns puts the organ's own memory back
    snapshot: Callable[[], Callable[[], None]] = lambda: (lambda: None)
    # reads the request whole, before it is split and whatever kind of message it is: the client's own tools
    whole: bool = False
    last: bool = False              # says what is left when nothing answered: it answers nothing itself


@dataclass
class Step:
    part: int
    move: str
    status: str                         # an Obs status, or "pass" / "closed"
    action: str = ""                    # what the decision head said


@dataclass
class State:
    request: str
    parts: list[str]
    done: list[tuple[str, Obs]] = field(default_factory=list)       # (move, observation) per part
    misses: list[tuple[str, Obs]] = field(default_factory=list)     # of the part in hand
    steps: list[Step] = field(default_factory=list)
    moves: int = 0
    graph: TurnGraph = field(default_factory=TurnGraph)
    unask: Callable[[], None] | None = None     # cancels what the last question armed
    wanted: dict = field(default_factory=dict)  # part -> a search a move left to the web move
    own_file: set = field(default_factory=set)  # parts that are about a file the person handed over
    tables: list = field(default_factory=list)  # read as tables, and they lack what was asked
    documents_failed: bool = False              # a document question was refused by the documents
    attempt: int = 1                            # which try this is, for the move now running
    tries: dict = field(default_factory=dict)   # (part, move) -> tries that reported something
    log: list = field(default_factory=list)     # every move run and every stop, in order
    kind: str = ""                              # what kind of message the part in hand is
    sure: float = 0.0
    wrote: bool = False                         # a save was kept for the part in hand, in any attempt at it
    sourced: Callable | None = None             # (obs, changes) -> what in it nothing accounts for, or ""
    pick: Callable | None = None                # (part, moves) -> (what kind of message it is, its moves)
    past: TurnGraph = field(default_factory=TurnGraph)      # the loops of this chat's earlier turns, joined: read, never written

    reopen: elsewhere.Reader | None = None      # does this message only say where to look for an earlier question?
    files: tuple = ()                           # the files the person chose, for the question asked again
    place: str = ""                             # the one place the person said to look: set while that question is asked again

    @property
    def known(self) -> TurnGraph:
        """The past and this turn as one graph, as it stands in this round."""
        return chat_graph.extend(self.past, self.graph)

    @property
    def part(self) -> int:
        return len(self.done)


@dataclass
class Result:
    status: str                         # done | missing | ambiguous | failed | pass
    text: str
    move: str
    state: State
    data: dict = field(default_factory=dict)


class RuleHead:
    """The decision head until a trained one is loaded: what the organ said about itself."""

    def decide(self, view: GraphView) -> Decision:
        last = view.observations[-1]
        # an organ that may write and could not finish is asking for something
        asks = last["status"] == "ambiguous" or (
            last.get("owns") and last["status"] != "done" and not last.get("wants"))
        return Decision("finish" if last["status"] == "done" else "clarify" if asks else "continue")


def figure(obs: Obs) -> str:
    """The figure of an observation: the one it names, else the only number in its text."""
    if obs.value:
        return obs.value
    found = {m.group().strip() for m in _NUMBER.finditer(obs.text)}
    return found.pop() if len(found) == 1 else ""


def _split(request: str) -> list[str]:
    """Parts only when a later one points back at an earlier result; otherwise the whole request."""
    nodes = plan.build(request)
    return [n.text for n in nodes] if any(n.needs is not None for n in nodes) else [request]


def _view(state: State, request: str, owns: bool = False) -> GraphView:
    g = state.graph
    seen = tuple({"move": n["data"]["move"], "status": n["data"]["status"], "text": n["data"]["text"],
                  **({"wants": n["data"]["wants"]} if n["data"].get("wants") else {})}
                 for n in g.nodes().values() if n["for"] == request and "move" in n["data"])
    if owns and seen:
        seen = (*seen[:-1], {**seen[-1], "owns": True})
    # what a move answered is judged against the question as it read it: the words that only said in
    # which file are used up, and no line of that file repeats them
    mine = [n for n in g.nodes().values() if n["for"] == request and "move" in n["data"]]
    read_as = (mine[-1]["data"].get("data") or {}).get("read_as") if mine else ""
    return GraphView("turn", read_as or g.requests()[request]["data"]["text"], len(g.commits), seen,
                     max(0, MAX_MOVES - state.moves), open=() if g.support(request) else (request,),
                     before=tuple(s.line for s in chat_graph.steps(state.known)), waiting=chat_graph.left_open(state.past))


def _commit(state: State, request: str, move: str, obs: Obs, parents: tuple[str, ...]) -> str:
    kind = "miss" if obs.status != "done" else ("value" if obs.value else "evidence")
    return state.graph.add(kind, {"status": obs.status, "text": obs.text, "value": obs.value,
                                  "move": move, **({"wants": obs.data["wants"]} if obs.data.get("wants") else {}),
                                  # everything the move reported, so the graph says why, not only what
                                  "data": dict(obs.data)},
                           move, for_=request, parents=parents)


def _judged(data: dict) -> list[dict]:
    """What the organ's own judge said on each reading, as codes: no page or file text."""
    why = data.get("why")
    said = [(t.get("way"), t.get("status"), t.get("why")) for t in (why or {}).get("tries", ())]
    said += [(s.get("way"), s.get("outcome"), s.get("why")) for s in data.get("steps") or ()
             if s.get("step") == "judge"]
    return [{"way": way, "outcome": outcome, "stage": (w or {}).get("stage"),
             "decision": (w or {}).get("decision")} for way, outcome, w in said]


def _stop(state: State, why: str, rounds: int) -> None:
    state.log.append({"part": state.part, "stop": why, "rounds": rounds})
    observe.emit("debug", "stop", part=state.part, why=why, rounds=rounds)


def _try(part: str, request: str, parents: tuple[str, ...], moves: Sequence[Move], state: State,
         head: DecisionHead, several: bool, txn=None, closing: bool = True):
    """(move, obs, action, node) that ends this part, or None when nothing did.
    `closing`: may the moves that only say what is left run? Not for a reading of the question.

    The moves are tried in order, and again while the last round turned up something new: what one
    organ found can be what another needed.

    A move that failed may ask for another round with data["more"]. It is then run again and told
    which try this is (state.attempt), and it has to do something it has not done: read further,
    ask otherwise. One with nothing different to try does not ask, or answers None.
    """
    tally = rules.Tally(moves=state.moves, wrote=state.wrote)
    stated = reading.read(part)     # one reading of the part, held against every store result
    state.log.append({"part": state.part, "read": {"figures": sorted(stated.figures),
                                                   "day": str(stated.day or "")}})
    chosen: dict = {}
    if state.pick:                  # what kind of message it is decides who is asked, once
        chosen, moves = state.pick(part, moves)
        state.kind, state.sure = chosen["kind"], chosen["sure"]
        state.log.append({"part": state.part, **{k: v for k, v in chosen.items() if k != "free"}})
        observe.emit("debug", "kind", text={"request": part}, kind=chosen["kind"], sure=chosen["sure"])
    state.misses = []
    halved: list[str] = []           # what a store lost of this part: nobody else saves it unasked
    best = None                      # the last result that was kept but did not finish the request
    seen: set[tuple[str, str]] = set()
    fresh = True
    only: set[str] | None = None        # a repeat that nothing new justifies is for who asked
    passes = 0
    while fresh and rules.may_round(tally):
        fresh, again = False, set()
        passes += 1
        first = passes == 1
        tally = replace(tally, rounds=passes)
        for move in moves:
            if (only is not None and move.name not in only) or (move.last and not closing):
                continue
            if tally.moves >= MAX_MOVES:
                break
            owns = move.writes(part)
            # one writer per request: no second organ writes after one claimed it or in a chain
            if not rules.may_run(tally, owns, several):
                if first:
                    state.steps.append(Step(state.part, move.name, "closed"))
                    state.log.append({"part": state.part, "move": move.name, "round": passes,
                                      "outcome": "closed"})
                continue
            point = txn.savepoint() if txn else None
            restore = move.snapshot()

            def undo():
                if txn:
                    txn.rollback(point)
                restore()
            key = (part, move.name)         # an inner question starts at its own first try
            state.attempt = state.tries.get(key, 0) + 1
            entry = {"part": state.part, "move": move.name, "round": passes,
                     "attempt": state.attempt}
            state.log.append(entry)
            started = time.perf_counter()
            try:
                obs = move.run(part, state)
            except BaseException as exc:
                entry.update(outcome="crashed", error=type(exc).__name__)
                observe.emit("error", "crash", text={"message": str(exc), "request": part},
                             move=move.name, error=type(exc).__name__, attempt=state.attempt)
                raise
            finally:
                entry["ms"] = round((time.perf_counter() - started) * 1000, 1)
            entry["outcome"] = "pass" if obs is None else obs.status
            if obs is not None and (judged := _judged(obs.data)):
                entry["judged"] = judged
            observe.emit("debug", "move", text={"request": part, "said": obs.text if obs else ""},
                         **{k: v for k, v in entry.items() if k != "ms"}, ms=entry["ms"])
            if obs is not None:
                state.tries[key] = state.attempt
            changes = txn.changes(point) if txn else []
            if obs is None:
                if rules.settle(tally, rules.Seen(passed=True, changed=bool(changes)))[2]:
                    undo()          # it saved something and then said the request is not its own
                    entry["undone"] = len(changes)
                if first:
                    state.steps.append(Step(state.part, move.name, "pass"))
                continue
            # refused: the organ read and would not answer. On record, never the reply.
            quiet = bool(obs.data.get("refused"))
            # a read that found nothing, or a refusal of the words, has not taken the request
            passed_on = bool(obs.data.get("read_miss") or obs.data.get("released")) and not changes
            lacks = _lacks(stated, obs, changes)
            if changes and chosen and not chosen["saves"] and move.name not in chosen["free"]:
                lacks = [*lacks, say(None, "loop.asked")]
            if obs is not None and obs.data.get("lost"):
                halved = [say(None, "loop.everything")]
            if halved and changes and not lacks and obs.status != "ambiguous":      # a question names what is open
                lacks = halved
            if lacks and (changes or obs.data.get("store")) and stated.every:
                halved = lacks
            if changes and tally.wrote and not lacks:
                lacks = [say(None, "loop.second")]
            unsaid = "" if lacks or quiet or not state.sourced else state.sourced(obs, changes)
            if unsaid:      # nobody may say it: undone, on record, and another round gets the part
                tally = rules.settle(tally, rules.Seen(lacks=True, changed=bool(changes)))[0]
                entry.update(action="repair", unsourced=unsaid)
                undo()
                state.moves = tally.moves
                state.graph.commit("decision", [], decision="continue", reason="unsourced: %s" % unsaid)
                state.steps.append(Step(state.part, move.name, obs.status, "repair"))
                state.misses.append((move.name, Obs("failed", CANNOT, data={"unsourced": unsaid})))
                continue
            attest.read("asked", lacks)     # figures and days of the message itself
            if lacks:       # it did something else than was said: undone, and the others get the part
                tally = rules.settle(tally, rules.Seen(lacks=True, changed=bool(changes)))[0]
                entry.update(action="repair", unused=lacks)
                undo()
                state.moves = tally.moves
                state.graph.commit("decision", [], decision="continue", reason="unused: %s" % ", ".join(lacks))
                state.steps.append(Step(state.part, move.name, obs.status, "repair"))
                state.misses.append((move.name, Obs("failed", say(None, "loop.unused", value=", ".join(lacks)),
                                                    data={"unused": lacks})))
                continue
            what = rules.Seen(changed=bool(changes), repeat=(move.name, obs.text) in seen, quiet=quiet,
                              more=bool(obs.data.get("more")), passed_on=passed_on, done=obs.status == "done",
                              asks=obs.status == "ambiguous" or bool(obs.data.get("tool_calls")),
                              wants=bool(obs.data.get("wants")), owns=owns and not passed_on)
            was = tally
            if what.repeat:
                tally = rules.settle(was, what)[0]
                entry["action"] = "same as before"
                undo()                          # the same result again: its effects do not count twice
                continue
            seen.add((move.name, obs.text))
            fresh = fresh or obs.status == "done"       # a round of misses teaches nothing
            state.moves += not quiet                    # a refusal spends no other move's turn
            if (quiet or what.more) and changes:        # not an ending: nothing it saved stays
                undo()
                entry["undone"], changes = len(changes), []
            node = _commit(state, request, move.name, obs, parents)
            for store, key, before, after in changes:
                state.graph.stage(request, store, key, before, after, move.name, parents=(node,))
            if quiet or what.more:                      # not an ending
                tally = rules.settle(was, what)[0]
                state.graph.commit("decision", [], decision="continue", reason=obs.text)
                state.steps.append(Step(state.part, move.name, obs.status, "continue"))
                entry.update(action="continue", more=bool(obs.data.get("more")),
                             refused=quiet)
                if obs.data.get("more") and state.attempt < MAX_MOVES:
                    again.add(move.name)
                continue
            known = rules.ruled(what)
            if known:
                action, why = known, _WHY[known, obs.status == "done"]
            else:       # an answer that changed nothing: did it fulfil the request?
                view = _view(state, request)
                said = head.decide(view)
                action, why = said.action, said.reason
                try:
                    check_decision(said, view)
                except HeadError as err:        # the head asked for what code does not allow
                    action = "abstain" if not view.steps_left else "continue"
                    why = "refused %s: %s" % (said.action, err)
                if action in ("clarify", "call"):       # an answer is not a question
                    action, why = "continue", "refused %s: nothing was asked" % said.action
            tally, action, taken_back = rules.settle(was, replace(what, said=action))
            state.graph.commit("decision", [], decision=action, reason=why)
            state.steps.append(Step(state.part, move.name, obs.status, action))
            entry.update(action=action, because=why)
            if taken_back:
                state.graph.revert(node, why or "did not help")   # the changes go with it
                undo()
                if obs.data.get("looked") and obs.status == "done":
                    # it went outside and that answer is not said: nor is a miss that
                    # speaks only of the user's own data, or asks for the search just made
                    state.misses.append((move.name, Obs("failed", CANNOT, data={"looked": True})))
            state.wrote = tally.wrote
            if action in rules.ENDS and not taken_back:
                state.unask = undo              # for a result that ends up not being sent
            if action == "finish":
                if obs.status == "done":
                    state.graph.mark(request, "fulfilled", why)
                _stop(state, action, passes)
                return move.name, obs, action, node
            if action in ("clarify", "abstain"):
                state.graph.mark(request, "waiting" if action == "clarify" else "impossible", why or obs.text)
                _stop(state, action, passes)
                return move.name, obs, action, node
            if obs.status != "done":
                state.misses.append((move.name, obs))
                if best and best[3] == node:
                    best = None
            elif action != "repair":
                best = (move.name, obs, "partial", node)
        only = None if fresh else again
        fresh = fresh or bool(again)
    _stop(state, "move cap" if state.moves >= MAX_MOVES else "nothing new", passes)
    return best


MAX_DEPTH = 2          # descriptions inside descriptions


def _lacks(stated: reading.Reading, obs: Obs, changes: list) -> list[str]:
    """What a store did or showed without: only results over the user's records are held to it."""
    got = obs.data.get("result")
    got = got if isinstance(got, dict) else {}
    pending = got.get("status") in ("pending_confirm", "confirm")
    if not (obs.data.get("store") or changes) or not (obs.status == "done" or pending):
        return []       # a refusal or a question has not claimed to have done it
    proposed = got.get("changes") if pending else None
    lacks = reading.unused(stated, obs.text, [*changes, proposed] if proposed else changes,
                           tuple(len(v) for v in got.values() if isinstance(v, list)))
    asked = obs.data.get("asked")       # a lookup that lists rows none of which mention it
    if asked and asked.rstrip("s") not in obs.text.lower():
        lacks.append(asked)
    return lacks


# why code decided, for the record
_WHY = {("clarify", False): "waiting on the user or the client's tool", ("clarify", True): "waiting on the user or the client's tool",
        ("continue", False): "nothing states it yet", ("continue", True): "a search is still to be made",
        ("finish", False): "the organ that may write has the say on a statement", ("finish", True): "saved, or the writer's own answer"}


def _answered(got) -> bool:
    return bool(got) and got[2] == "finish" and got[1].status == "done"


MAX_READINGS = 3


def _drop(state: State, got) -> None:
    """A result that is not sent keeps nothing it saved or armed."""
    if got and got[2] in ("finish", "clarify") and state.unask:
        state.unask()
        state.unask, state.wrote = None, False


def _through(part: str, request: str, parents: tuple[str, ...], moves: Sequence[Move], state: State,
             head: DecisionHead, several: bool, txn, value_of, depth: int = 0, readings=None):
    """`_try`, and when the whole question is not answered, its inner question first and then the
    question again with that value in place of the description."""
    if state.reopen and not depth and (again := state.reopen(part, state.past)):
        return _again(part, request, again, moves, state, head, several, txn, value_of)
    # a follow-up with an open reference: each thing it could mean, until one is answered
    unsure = None                       # an answered reading the head is only fairly sure of
    read_as: list = []                  # what the readings that found nothing said
    for reading in (readings(part)[:MAX_READINGS] if readings and not depth else []):
        child = state.graph.request(reading)
        got = _through(reading, child, (), moves, state, head, several, txn, value_of, depth + 1)
        if _answered(got):
            state.graph.mark(request, "fulfilled", "answered as: " + reading)
            return got
        if got and got[1].status == "done" and got[2] == "partial":
            unsure = unsure or got
        else:
            read_as = read_as or state.misses
            state.graph.mark(child, "impossible", "that reading found nothing")
            _drop(state, got)
    if unsure:          # better than the words with the reference left open
        return unsure
    got = _try(part, request, parents, moves, state, head, several, txn, closing=not depth)
    if read_as and not got and context.unnamed(part):
        state.misses = read_as          # "who do you mean" would be wrong: it was worked out
    split = None if value_of is None or _answered(got) or depth >= MAX_DEPTH else followup.decompose(part)
    if split is None:
        return got
    # "did you mean" about a question that has an inner question is answered by solving that one
    # first; what the asking left pending is dropped only if that works
    unsend = state.unask if got and got[2] in ("finish", "clarify") else None
    inner, outer = split
    misses = state.misses
    child = state.graph.request(inner)
    found = _through(inner, child, (), moves, state, head, several, txn, value_of, depth + 1)
    if not _answered(found):
        if found and found[2] in ("finish", "clarify") and state.unask is not unsend:
            _drop(state, found)             # the inner question is never sent: nothing may wait on it
    # an inner answer the head is only fairly sure of still gives a value: the question asked with
    # it is judged again, and the reply shows both sources
    usable = found and found[1].status == "done" and found[2] in ("finish", "partial")
    value = value_of(inner, found[1].text) if usable else ""
    if not value:
        state.graph.mark(child, "impossible", "no value for the inner question")
        state.misses = misses
        return got
    held, state.wrote = state.wrote, True      # a question again, and what `got` armed may yet go: no save here
    asked = _try(outer.replace("{value}", value), request, (found[3],), moves, state, head, several, txn)
    state.wrote = held
    if not _answered(asked):
        state.misses = misses
        return got
    if unsend:
        unsend()
        state.unask = None
    move, obs, action, node = asked             # the reply shows both steps, each with its source
    return move, Obs(obs.status, "%s\n\n%s" % (found[1].text, obs.text), obs.value, obs.data), action, node


def _again(part: str, request: str, again: elsewhere.Again, moves: Sequence[Move], state: State,
           head: DecisionHead, several: bool, txn, value_of):
    """The earlier question, asked again where the person says it is. What that place says is the
    answer, a miss too: no other move gets the message that only said where to look."""
    text = elsewhere.question(state.past, again, part)
    child = state.graph.request(text, "elsewhere", parents=(request,))
    state.graph.commit("decision", [], decision="continue",
                       reason="again: %s in %s" % (chat_graph.where(state.past, again.node), again.place))
    held, state.pick, state.place, state.files = state.pick, elsewhere.only(again.place), again.place, again.files
    try:
        got = _through(text, child, (), moves, state, head, several, txn, value_of, depth=1)
    finally:
        state.pick, state.place, state.files = held, "", ()
        state.wanted.pop(state.part, None)      # a search that place asked for: they said where to look
    if got:
        if _answered(got):
            state.graph.mark(request, "fulfilled", "asked again: " + text)
        return got
    state.graph.mark(child, "impossible", "not found in %s" % again.place)
    if not state.misses:
        state.misses = [("elsewhere", Obs("missing", say({"ask": text}, "elsewhere." + again.place), data={"trace": "Elsewhere: not in " + again.place}))]
    return None


def run(request: str, moves: Sequence[Move], head: DecisionHead | None = None, txn=None,
        value_of: Callable[[str, str], str] | None = None,
        readings: Callable[[str], list[str]] | None = None,
        prepare: Callable[[str], str] | None = None,
        check: Callable[[Obs], Obs] | None = None,
        pick: Callable | None = None, sourced: Callable | None = None, past: TurnGraph | None = None,
        reopen: elsewhere.Reader | None = None) -> Result:
    """`value_of(question, answer text)`: the span of the answer that is the value asked for."""
    head, past = head or RuleHead(), past or TurnGraph()
    log: list = []
    if prepare:             # references are filled in before the request is split
        said, request = request, prepare(request)
        log.append({"part": 0, "move": "prepare", "outcome": "changed" if request != said else "same"})
    if check:
        moves = [_checked(m, check) for m in moves]
    front, moves = [m for m in moves if m.whole], [m for m in moves if not m.whole]
    graph, steps, spent = {}, [], 0
    if front:
        state = State(request, [request], log=log, sourced=sourced, past=past)
        try:
            result = _run(request, front, head, txn, state, value_of, None)
        except BaseException as exc:
            exc.graph, exc.loop = state.graph, state.log
            raise
        if result.status != "pass":
            return result
        graph, steps, spent = {"graph": state.graph}, state.steps, state.moves
    state = State(request, _split(request), log=log, pick=pick, sourced=sourced, steps=steps, moves=spent, past=past,
                  reopen=reopen, **graph)
    start = txn.savepoint() if txn else None
    try:
        result = _run(request, moves, head, txn, state, value_of, readings)
    except BaseException as exc:
        exc.graph, exc.loop = state.graph, state.log    # a turn that dies still has what it did
        raise
    if result.status != "pass" or len(state.parts) < 2:
        return result
    # half a chain is not answered: the split is rolled back, on record, and the request taken whole
    for node in list(state.graph.requests()):
        state.graph.revert(node, "a part had no answer")
    if txn:
        txn.rollback(start)
    whole = State(request, [request], steps=state.steps, moves=state.moves, graph=state.graph,
                  log=state.log, pick=pick, sourced=sourced, past=past, reopen=reopen)
    try:
        return _run(request, moves, head, txn, whole, value_of, readings)
    except BaseException as exc:
        exc.graph, exc.loop = whole.graph, whole.log
        raise


def _checked(move: Move, check: Callable[[Obs], Obs]) -> Move:
    """The same move, its result checked before anything judges or keeps it."""
    def run(part, state):
        got = move.run(part, state)
        return None if got is None else check(got)
    return Move(move.name, run, move.writes, move.snapshot, move.whole, move.last)


def _run(request: str, moves: Sequence[Move], head: DecisionHead, txn, state: State,
         value_of=None, readings=None) -> Result:
    several = len(state.parts) > 1
    ids: list[str] = []
    for i, text in enumerate(state.parts):          # every part is on the graph before any runs
        needs = ids[-1] if i and plan._BACK.search(text) else ""
        ids.append(state.graph.request(text, needs=needs))
    found: list[str] = []
    for i, part in enumerate(state.parts):
        parents: tuple[str, ...] = ()
        if i and plan._BACK.search(part):
            value = figure(state.done[-1][1])
            if not value:
                return Result("pass", "", "", state)
            part = plan._BACK.sub(lambda _m: value, part, count=1)
            parents = (found[-1],)
        state.wrote, state.unask = False, None
        got = _through(part, ids[i], parents, moves, state, head, several, txn, value_of, readings=readings)
        if got is None:
            # nothing answered: the first miss says what is wanted, as the organ put it. Once
            # the question went outside, it was not about the user's own data, so a miss
            # worded about that data is not the reply. Their own table, read and lacking it, is
            if several:
                return Result("pass", "", "", state)
            if state.misses:
                move, obs = max(state.misses, key=lambda m: (bool(m[1].data.get("lacks")), bool(m[1].data.get("looked"))))
                return Result(obs.status, obs.text, move, state, obs.data)
            # everything that answered was rolled back: none of it is said
            return Result("failed" if state.moves else "pass", CANNOT if state.moves else "", "", state)
        move, obs, action, node = got
        if action == "partial":
            if several:
                return Result("pass", "", move, state)
            return Result("partial", obs.text, move, state, obs.data)
        if action == "abstain":
            if obs.status == "done":        # its answer was rolled back with it
                return Result("failed", CANNOT, move, state)
            return Result("failed", obs.text or CANNOT, move, state, obs.data)
        if action == "clarify":
            status = "ambiguous" if obs.status == "done" else obs.status
            return Result(status, obs.text, move, state, obs.data)
        state.done.append((move, obs))
        found.append(node)
    move, last = state.done[-1]
    text = "\n\n".join(obs.text for _, obs in state.done)
    return Result(last.status, text, move, state, last.data)
