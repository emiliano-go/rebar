"""New wording, the one thing rebar says that nobody wrote before: a note, a mail, a text said another way.

A small model writes, code decides. Every figure, date, name and address in a draft must stand in the
request, every figure of the request must come back in it, and a draft that fails is written again.
It is said to be a draft, and it is no source: the graph keeps that one was made, not what it says.
Which drafts pass is `passes`, proven in proofs/RebarDraft.lean. Whether a draft is well written, or
says a thing without figure or name that the person did not say, is not proven.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable, Iterable
from typing import NamedTuple

TRIES = 4
MOST = 220          # tokens of one draft
IDLE = 300          # seconds without a request after which the writer's memory is given back
_GAP = re.compile(r"\[[^\]\n]{1,40}\]")
_FIGURE = re.compile(r"\d+(?:[.,:]\d+)*")
_ADDRESS = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+")
_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
_CALENDAR = frozenset("""monday tuesday wednesday thursday friday saturday sunday january february march april june july august
september october november december today tomorrow yesterday tonight""".split())
_NUMBERS = {w: str(n) for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}

SYSTEM = "You write short texts for the user, in their voice, ready to send. Say only what the user said. Add no facts, reasons, dates or names."
# how it is asked to write, not what about: none is taken from a test or from anybody's chat
SHOWN = (("write a message to the school that Leo is ill and stays home today", "Hello,\n\nLeo is ill, so he will stay home today.\n\nThank you."),
         ("say this more kindly: you forgot the keys again", "It looks like the keys were forgotten again. Could you try to remember them next time?"),
         ("write to the bakery and ask if they can deliver a cake on friday", "Hello,\n\nCould you deliver a cake on Friday?\n\nThank you."),
         ("clean this up: he dont know where is the meeting", "He doesn't know where the meeting is."),
         ("write a few lines about an old bicycle", "The old bicycle leans against the wall,\nits bell gone quiet, its paint worn thin.\nStill, the wheels remember every road."))


class Marks(NamedTuple):
    figures: frozenset[str]     # numbers and the days they may stand for
    names: frozenset[str]       # names, days and addresses


class Draft(NamedTuple):
    text: str
    left_out: tuple[str, ...]   # figures of the request it does not have


def marks(text: str, every_word: bool = False) -> Marks:
    """What in a text can be a claim: figures, days, addresses, and words written as names.
    `every_word`: of the request, where any word may come back as a name."""
    text = _GAP.sub(" ", text)
    names = {a.lower().rstrip(".,;)") for a in _ADDRESS.findall(text)}
    bare = _ADDRESS.sub(" ", text)
    figures = {f.replace(",", ".") for f in _FIGURE.findall(bare)}
    for line in bare.splitlines():
        words = list(_WORD.finditer(line))
        # a line of nothing but names is how a letter is signed
        signed = bool(words) and len(words) <= 3 and all(w[0][0].isupper() for w in words) and line.rstrip()[-1:].isalpha()
        for i, word in enumerate(words):
            low = word[0].lower()
            opens = not signed and (i == 0 or bool(re.search(r"[.!?:]\W*$", line[:word.start()])))
            if low in _NUMBERS and every_word:
                figures.add(_NUMBERS[low])
            if every_word or low in _CALENDAR and not (opens and low in ("today", "tomorrow", "tonight", "yesterday")) \
                    or word[0][0].isupper() and not opens and low not in ("i", "i'm", "i’m", "i'd", "i’d", "i'll", "i’ll", "i've", "i’ve"):
                names.add(low.removesuffix("'s").removesuffix("’s"))
    return Marks(frozenset(figures), frozenset(names))


def passes(claims: Iterable[str], asked: Iterable[str]) -> bool:
    """Nothing claimed that was not asked. proofs/RebarDraft.lean"""
    return set(claims) <= set(asked)


def best(drafts: Iterable[tuple[str, frozenset[str], frozenset[str]]], asked: frozenset[str], needed: frozenset[str]) -> tuple[str, frozenset[str]] | None:
    """Of (text, claims, figures) the first that passes and leaves nothing out, else the one that
    passes and leaves out least, with what it leaves out. proofs/RebarDraft.lean"""
    kept = None
    for text, claims, figures in drafts:
        if not passes(claims, asked):
            continue
        lost = needed - figures
        if kept is None or len(lost) < len(kept[1]):
            kept = (text, lost)
        if not lost:
            break
    return kept


def write(request: str, model: Callable[[str, int], str] | None = None, seen: Callable[[str, bool], None] = lambda text, ok: None) -> Draft | None:
    """The draft to show, or None when none of the tries kept to the request."""
    model = model or _model
    asked = marks(request, every_word=True)
    allowed = asked.figures | asked.names
    said = frozenset(f.replace(",", ".") for f in _FIGURE.findall(_ADDRESS.sub(" ", request)))

    def drafts():
        for at in range(TRIES):
            text = model(request, at).strip()
            found = marks(text)
            claims, spelt = found.figures | found.names, marks(text, every_word=True).figures
            ok = bool(text) and passes(claims, allowed)
            seen(text, ok)
            if text:
                yield text, frozenset(claims), found.figures | spelt
    got = best(drafts(), allowed, said)
    return Draft(got[0], tuple(sorted(got[1]))) if got else None


# ---- the model: one process of its own, started when something is to be written

_LOCK = threading.Lock()
_RUN: dict = {}


def _stop() -> None:
    run = _RUN.pop("run", None)
    if run:
        run.terminate()
        run.wait(10)


atexit.register(_stop)


def _serve() -> int:
    """The port of the running writer."""
    if _RUN.get("run") is not None and _RUN["run"].poll() is None:
        return _RUN["port"]
    program, weights = os.environ.get("REBAR_WRITER_BIN"), os.environ.get("REBAR_WRITER_MODEL")
    if not program or not weights or not os.path.exists(program) or not os.path.exists(weights):
        raise FileNotFoundError("the writer needs REBAR_WRITER_BIN and REBAR_WRITER_MODEL")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    run = subprocess.Popen([program, "-m", weights, "--host", "127.0.0.1", "--port", str(port), "-c", "1024", "-np", "1",
                            "-t", os.environ.get("REBAR_WRITER_THREADS", "4"), "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _RUN.update(run=run, port=port)
    until = time.monotonic() + 60
    while time.monotonic() < until:
        if run.poll() is not None:
            raise RuntimeError("the writer stopped as it started: %s" % run.returncode)
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=1)
            return port
        except OSError:
            time.sleep(0.1)
    _stop()
    raise TimeoutError("the writer did not start")


def _rest() -> None:
    with _LOCK:
        if time.monotonic() - _RUN.get("used", 0) >= IDLE:
            _stop()


def _model(request: str, at: int) -> str:
    """One draft; the first as the model likes best, each later one looser."""
    turns = [{"role": "system", "content": SYSTEM}]
    for asked, wrote in SHOWN:
        turns += [{"role": "user", "content": asked}, {"role": "assistant", "content": wrote}]
    body = {"messages": [*turns, {"role": "user", "content": request}], "max_tokens": MOST, "temperature": 0.3 * at, "seed": at, "cache_prompt": True}
    with _LOCK:
        port = _serve()
        ask = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(ask, timeout=60) as answer:
            got = json.load(answer)["choices"][0]
        _RUN["used"] = time.monotonic()
    timer = threading.Timer(IDLE + 1, _rest)
    timer.daemon = True
    timer.start()
    return "" if got.get("finish_reason") == "length" else got["message"]["content"]      # cut off is not written
