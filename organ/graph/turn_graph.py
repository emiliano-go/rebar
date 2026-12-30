"""The turn graph: every step of the loop as a commit, like git. Nothing is edited or deleted.

A node is a request (something asked), evidence or a value (something found), a miss, a change
(something to write, with what was there before), or a reply. A rollback is a new commit that
reverts a node; whatever was built on it stops counting too, and its request reopens. A change
is only staged: it reaches the records through apply(), after the request is fulfilled.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from organ.graph.errors import GraphError
from organ.internal.ledger import json_value
from organ.graph.store import EvidenceStore

KINDS = ("request", "call", "evidence", "value", "miss", "change", "reply")
SUPPORTS = ("evidence", "value", "change")      # what can fulfil a request
MARKS = ("fulfilled", "waiting", "impossible")


class TurnGraph:
    def __init__(self, commits: list[dict[str, Any]] | None = None) -> None:
        self._commits: list[dict[str, Any]] = copy.deepcopy(commits or [])

    # ---- writing: every method appends one commit

    def commit(self, move: str, ops: list, decision: str = "", reason: str = "") -> int:
        self._commits.append({"n": len(self._commits) + 1, "move": move, "decision": decision,
                              "reason": reason, "ops": json_value(ops, "ops", GraphError)})
        return len(self._commits)

    def add(self, kind: str, data: dict, move: str, for_: str = "", parents: tuple[str, ...] = (),
            reason: str = "") -> str:
        if kind not in KINDS:
            raise GraphError("unknown_kind", kind)
        known = self.nodes(live_only=False)
        for ref in (*parents, *((for_,) if for_ else ())):
            if ref not in known:
                raise GraphError("unknown_node", ref)
        node_id = "n%d" % (len(known) + 1)
        self.commit(move, [["node", {"id": node_id, "kind": kind, "data": data, "for": for_,
                                     "parents": list(parents)}]], reason=reason)
        return node_id

    def request(self, text: str, move: str = "input", needs: str = "", required: bool = True,
                parents: tuple[str, ...] = ()) -> str:
        return self.add("request", {"text": text, "needs": needs, "required": required}, move,
                        parents=parents)

    def stage(self, for_: str, store: str, key: str, before: Any, after: Any, move: str,
              irreversible: bool = False, parents: tuple[str, ...] = (), status: str = "done") -> str:
        data = {"status": status, "store": store, "key": key, "before": before, "after": after,
                "irreversible": irreversible}
        return self.add("change", data, move, for_=for_, parents=parents)

    def revert(self, node_id: str, reason: str, move: str = "decision") -> None:
        if node_id not in self.nodes():
            raise GraphError("unknown_node", node_id)
        if node_id in self.applied():
            raise GraphError("already_applied", node_id)
        self.commit(move, [["revert", node_id]], decision="repair", reason=reason)

    def mark(self, request_id: str, mark: str, reason: str, move: str = "decision") -> None:
        if mark not in MARKS:
            raise GraphError("unknown_mark", mark)
        self.commit(move, [["mark", request_id, mark]], reason=reason)

    def apply(self, read: Callable[[str, str], Any], write: Callable[[dict], None]) -> list[str]:
        """Write the live staged changes. Refused while a required request is open, and for a
        record that no longer holds what the change was made against."""
        if not self.can_finish():
            raise GraphError("not_fulfilled", "changes are applied only when the request is fulfilled")
        done = self.applied()
        written = []
        for node_id, node in self.nodes().items():
            if node["kind"] != "change" or node_id in done:
                continue
            data = node["data"]
            if read(data["store"], data["key"]) != data["before"]:
                raise GraphError("changed_underneath", "%s %s" % (data["store"], data["key"]))
            write(copy.deepcopy(data))
            self.commit("apply", [["applied", node_id]])      # one at a time, so a crash is visible
            written.append(node_id)
        return written

    def written(self) -> None:
        """Record that the live staged changes reached the records (a Txn wrote them)."""
        ids = [i for i, n in self.nodes().items() if n["kind"] == "change" and i not in self.applied()]
        if ids:
            self.commit("apply", [["applied", i] for i in ids])

    # ---- reading: the state is the commits folded in order

    def _ops(self, name: str):
        for c in self._commits:
            for op in c["ops"]:
                if op[0] == name:
                    yield op[1:]

    def nodes(self, live_only: bool = True) -> dict[str, dict]:
        reverted = {op[0] for op in self._ops("revert")}
        out: dict[str, dict] = {}
        dead: set[str] = set()
        for (node,) in self._ops("node"):
            if node["id"] in reverted or any(p in dead for p in node["parents"]) or node["for"] in dead:
                dead.add(node["id"])
                if live_only:
                    continue
            out[node["id"]] = copy.deepcopy(node)
        return out

    def applied(self) -> set[str]:
        return {op[0] for op in self._ops("applied")}

    def requests(self) -> dict[str, dict]:
        return {i: n for i, n in self.nodes().items() if n["kind"] == "request"}

    def rejected(self, text: str) -> bool:
        """Was an answer to the request reading `text` rolled back?"""
        asked = {i for i, n in self.requests().items() if n["data"]["text"] == text}
        gone = {op[0] for op in self._ops("revert")}
        return any(i in gone and n["for"] in asked for i, n in self.nodes(live_only=False).items())

    def support(self, request_id: str) -> list[dict]:
        return [n for n in self.nodes().values() if n["for"] == request_id
                and n["kind"] in SUPPORTS and n["data"].get("status") == "done"]

    def status(self, request_id: str) -> str:
        """open | fulfilled | waiting | impossible."""
        mark = ""
        for op in self._ops("mark"):
            if op[0] == request_id:
                mark = op[1]
        if mark == "fulfilled":
            # it takes the head's word and something behind it; a rollback reopens the request
            return mark if self.support(request_id) else "open"
        return mark or "open"

    def open_requests(self) -> list[str]:
        """Open requests whose dependency, if any, is fulfilled."""
        return [i for i, n in self.requests().items() if self.status(i) == "open"
                and (not n["data"]["needs"] or self.status(n["data"]["needs"]) == "fulfilled")]

    def can_finish(self) -> bool:
        required = [i for i, n in self.requests().items() if n["data"]["required"]]
        return bool(required) and all(self.status(i) == "fulfilled" for i in required)

    def staged_value(self, store: str, key: str, otherwise: Any = None) -> Any:
        """What a later read in this turn must see."""
        for node in reversed(list(self.nodes().values())):
            d = node["data"]
            if node["kind"] == "change" and (d["store"], d["key"]) == (store, key):
                return d["after"]
        return otherwise

    def evidence(self) -> EvidenceStore:
        """The live findings as the evidence store the composer reads."""
        store = EvidenceStore()
        for node in self.nodes().values():
            if node["kind"] in ("evidence", "value") and node["data"].get("status") == "done":
                value = node["data"].get("value") or node["data"].get("text", "")
                store.add("text", value, node["data"].get("move") or "loop",
                          source={"node": node["id"], "for": node["for"]})
        return store

    @property
    def commits(self) -> list[dict]:
        return copy.deepcopy(self._commits)

    def to_jsonl(self) -> str:
        return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in self._commits)

    @classmethod
    def from_jsonl(cls, text: str) -> "TurnGraph":
        commits = [json.loads(line) for line in text.splitlines() if line.strip()]
        if [c.get("n") for c in commits] != list(range(1, len(commits) + 1)):
            raise GraphError("invalid_graph", "commits are missing or out of order")
        return cls(commits)
