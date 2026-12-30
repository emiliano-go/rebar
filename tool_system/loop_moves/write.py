"""Something new to be written: a draft, held to what the person said."""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say
from organ.graph import writer
from organ.graph.big_loop import Move, Obs

from .base import Turn


def moves(turn: Turn) -> dict[str, Move]:
    def write(part, state):
        tries: list[bool] = []
        got = writer.write(part, seen=lambda _text, ok: tries.append(ok))
        trace = "Write: %d tries, %d kept to the request" % (len(tries), sum(tries))
        if got is None:
            return Obs("missing", say({"ask": part}, "write.none"), data={"trace": trace, "lacks": True})
        attest.read("draft", got.text)
        text = say({"ask": part}, "write.draft", draft=got.text)
        if got.left_out:
            text += "\n\n" + say({"ask": part}, "write.left_out", what=", ".join(got.left_out))
        # the graph keeps that a draft was made; what it says is no fact for a later turn
        return Obs("done", text, data={"trace": trace, "result": {"status": "done", "action": "draft"}})

    return {"write": Move("write", write)}
