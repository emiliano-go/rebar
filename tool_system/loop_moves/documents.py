"""A question the loaded documents answer."""
from __future__ import annotations

import re

from core_py.voice_lines import say
from organ.graph.big_loop import Move, Obs
from organ.graph.which_file import _GRAMMAR

from organ.internal.think import _words

from .base import Turn

_QUESTION = re.compile(r"\s*(what|which|who|whom|whose|when|where|why|how)\b", re.I)


ROUNDS = 4      # batches of passages judged for one question, so that other moves keep their turns


def _nearest(why: dict | None) -> tuple[str, str] | None:
    """The line the reader picked and would not call an answer, because it does not name what was asked
    about: (the quote with its file, what it does not name). Shown only to who said it is in there."""
    for one in reversed((why or {}).get("tries", ())):
        said = one.get("why") or {}
        if said.get("stage") == "subject" and said.get("quoted"):
            return said["quoted"], " ".join(said["missing"])
    return None


def _closest(why: dict | None, asks: str, name: str) -> tuple[str, str] | None:
    """The line of the one file that was read which the reader scored highest, when it shares a word with
    the question. It is shown as the closest line, never as the answer."""
    said = [s for one in (why or {}).get("tries", ()) for s in (one.get("why") or {}).get("sentences", ())]
    asked = {w for w in _words(asks) if w not in _GRAMMAR}
    said = [s for s in said if _words(s["text"]) & asked]
    return ("In %s: \u201c%s\u201d" % (name, max(said, key=lambda s: s["p"])["text"]), "") if said else None


def _which(part: str, got: dict) -> Obs:
    """Several files fit, or none fits all that was said: the person is shown them and asked."""
    ask = {"ask": part}
    rows = [say(ask, "files.line", n=i, name=f["name"], changed=f["changed"],
                why=", ".join(say(ask, "files.why." + way, word=word) for word, way in f["why"])) for i, f in enumerate(got["about"], 1)]
    return Obs("ambiguous", say(ask, "files.which", files="\n".join(rows)),
               data={"trace": "Documents: which file", "which_file": got["files"]})


def moves(turn: Turn) -> dict[str, Move]:
    readings: dict[str, dict] = {}      # this turn's reading: one record for each question
    described: dict[str, dict] = {}     # the files a part describes

    def meant(part: str, state) -> dict | None:
        """The files this part is about, when it speaks of some. What the person chose comes first."""
        if chosen := getattr(state, "files", ()):
            return {"files": list(chosen), "sure": True, "told": True, "kind_only": False,
                    **{k: v for k, v in turn.ctl.documents_find(part).items() if k in ("asks", "itself")}}
        if part not in described:
            described[part] = turn.ctl.documents_find(part)
        return described[part] if described[part]["files"] else None

    def find_file(part, state):
        """The message is about a file itself, and nothing before this answered it."""
        got = meant(part, state)
        if got is None:
            return None
        if not got["sure"]:
            return _which(part, got)
        about = turn.ctl.documents_find(got["files"][0], got["files"])["about"][0]
        if readings.get(part, {}).get("answered"):
            return None                         # it did say something: that stands or falls by itself
        if part in readings:    # read to its end for a question, and it does not say
            state.own_file.add(state.part)
            near = readings[part].get("near")
            return Obs("missing", say({"ask": part}, "files.near" if near else "files.silent", name=about["name"], changed=about["changed"], quote=near[0] if near else ""),
                       data={"trace": "Documents: not in that file", "lacks": True})
        if not got["itself"] and (short := turn.ctl.loop_lane("digest", part)):     # something was wanted of it: what it holds, in short
            from api_core import render
            return Obs("done", str(render(short)), data={"trace": "Documents: the file in short", "result": short})
        return Obs("done", say({"ask": part}, "files.one", name=about["name"], changed=about["changed"]),
                   data={"trace": "Documents: the file", "result": {"status": "done", "source": about["name"]}})

    def documents(part, state):
        # only a question: commands about documents are their own move
        if not (part.rstrip().endswith("?") or _QUESTION.match(part)):
            return None
        had_documents = getattr(turn.ctl, "docs", None) is not None
        number = getattr(state, "attempt", 1)     # each try reads passages no earlier one judged
        past = readings.get(part, {"judged": [], "more": True})
        if not past["more"]:
            return None
        file = meant(part, state)
        if file and file["itself"]:          # it asks for the file, not for what it says
            return _which(part, file) if not file["sure"] else None
        if file and not file["told"] and not file["sure"]:      # only words that stand in files: the search is for those
            file = None
        if file and not file["sure"] and not file["kind_only"]:
            return _which(part, file)
        asks = file["asks"] if file and file["sure"] else part
        got = turn.ctl.documents_answer(asks, past["judged"], past.get("kept", []), getattr(state, "tables", ()),
                                        *([file["files"]] if file else []))
        # refused, with passages it had not judged before: there may be others further down
        refused = got["answer"] is None and got["status"] == "abstain" and got["new"] > 0
        readings[part] = {"judged": got["judged"], "kept": got["kept"], "more": refused and number < ROUNDS,
                          "near": _nearest(got["why"]) or past.get("near")
                          or (_closest(got["why"], asks, file["files"][0]) if file and file["sure"] else None),
                          "answered": bool(got["answer"])}
        if state is not None:      # web waits while passages are left to judge
            state.documents_reading = not got["answer"] and readings[part]["more"]
        if not got["answer"]:
            if state is not None and not readings[part]["more"] \
                    and (had_documents or getattr(turn.ctl, "docs", None) is not None):
                state.documents_failed = True    # read to the end: the reply says so
            near = readings[part]["near"] if getattr(state, "place", "") == "documents" else None
            if near and not readings[part]["more"]:
                return Obs("missing", say({"ask": part}, "elsewhere.nearest", quote=near[0], missing=near[1]),
                           data={"trace": "Documents: nearest line", "why": got["why"], "nearest": True})
            if not refused:
                return None
            text = "Documents: round %d, not stated in %d passages" % (number, got["new"])
            return Obs("missing", text, data={"trace": text, "why": got["why"], "refused": True,
                                              "more": readings[part]["more"]})
        from api_core import render
        return Obs("done", str(render(got["answer"])),
                   data={"trace": "Documents: done", "why": got["why"],
                         "round": number, "result": got["answer"], **({"read_as": asks} if asks != part else {})})

    return {"documents": Move("documents", documents), "find_file": Move("find_file", find_file)}
