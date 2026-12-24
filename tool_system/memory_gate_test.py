#!/usr/bin/env python3
"""MemoryGate gates: personal-history detection and docs-lane arbitration.

The failure this pins: a first-person question about the owner's own
history routed to a record store that held nothing, and the turn ended in a
false abstention even though the archive held the evidence. The gate must
hand those turns to the docs lane without stealing clear store commands, and
must keep the store's refusal when the archive has nothing grounded.

Run: .venv/bin/python tool_system/memory_gate_test.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from core_py import memory_gate  # noqa: E402
from core_py.handle_exec import HandleExecMixin  # noqa: E402

FAILS = []
PASSES = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


# ---- synthetic engine ---------------------------------------------------

class FakeEngine(HandleExecMixin):
    """Only the surface _memory_gate reads: docs state, route dominance and
    the docs lane's answer."""

    docs = None

    def __init__(self, answer=None, dominant=False, manifest=None,
                 memory_answer=None):
        self._answer = answer
        self._memory_answer = memory_answer
        self._dominant = dominant
        self._manifest = manifest

    def _docs_manifest_path(self):
        return self._manifest or os.path.join(HERE, "no-such-manifest.json")

    def _route_is_dominant(self):
        return self._dominant

    def _docs_answer(self, text, memory_only=False):
        if memory_only and self._memory_answer is not None:
            return self._memory_answer
        return self._answer


SHOPPING = {"name": "shopping",
            "keywords": ["shopping", "list", "milk"],
            "strong_keywords": []}

ANSWER = {"status": "done", "tool": "docs", "action": "query",
          "value": "the blue bicycle", "source": "s000.md > 02 User"}
MEMORY_ANSWER = {"status": "done", "tool": "docs", "action": "query",
                 "value": "Johnson", "source": "memory"}


def _manifest():
    fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    fh.write("{}")
    fh.close()
    return fh.name


# ---- gates --------------------------------------------------------------

def detection():
    yes = [
        "What did I say about the car?",
        "Can you remind me what color the dinosaur book was?",
        "I was going through our previous chat - what was the venue?",
        "My kitchen is a mess again. Any tips for keeping it clean?",
        "How many days did I spend driving?",
        "Do I go to the gym more often than before?",
        "What did Caroline research?",
        "When did Melanie go camping in July?",
        "What is Caroline's identity?",
    ]
    no = [
        "add milk to my shopping list",
        "remove the meeting with Ana",
        "update the invoice amount to 20",
        "what is the capital of France",
        "show my contacts",
        "delete the last expense",
    ]
    for text in yes:
        gate("personal history: %s" % text[:44],
             memory_gate.personal_history(text), text)
    for text in no:
        gate("not personal history: %s" % text[:40],
             not memory_gate.personal_history(text), text)
    gate("an empty turn is not personal history",
         not memory_gate.personal_history(""))


def store_naming():
    gate("a store named by its own word blocks the handoff",
         memory_gate.names_store("what is on my shopping list", SHOPPING))
    gate("a strong keyword names the store",
         memory_gate.names_store("how many dollars did that cost",
                                 {"name": "expenses",
                                  "strong_keywords": ["dollars"]}))
    gate("an ordinary word in the sentence is not the store",
         not memory_gate.names_store("how many hours did I drive",
                                     {"name": "expenses",
                                      "strong_keywords": []}))
    gate("no spec names no store", not memory_gate.names_store("anything", None))


def answer_shape():
    gate("a grounded answer is accepted",
         memory_gate.acceptable_answer(ANSWER))
    gate("an abstention is not an answer",
         not memory_gate.acceptable_answer(
             {"status": "abstain", "reason": "no_record"}))
    gate("an empty value is not an answer",
         not memory_gate.acceptable_answer(
             {"status": "done", "value": "   "}))
    gate("a bare archive heading is not an answer",
         not memory_gate.acceptable_answer(
             {"status": "done", "value": "## 00 User (2023/05/24)"}))
    gate("a turn heading inside the text is not an answer",
         not memory_gate.acceptable_answer(
             {"status": "done",
              "value": "some words\n## 01 Assistant (2023/05/24)"}))
    gate("a refusal dict is not an answer",
         not memory_gate.acceptable_answer(None))
    gate("a pronoun fragment is not an answer",
         not memory_gate.acceptable_answer(
             {"status": "done", "value": "they're"}))


def fact_attributes():
    gate("a question's attribute matches its own title",
         memory_gate.title_matches(
             "What was my last name before I changed it?", "last name"))
    gate("a title word inside another word is not a match",
         not memory_gate.title_matches(
             "What was my last name before I changed it?", "credit history"))
    gate("a neighbour topic is not the asked attribute",
         not memory_gate.title_matches("what is my office", "office wifi"))
    gate("a compound topic matches when both words are asked",
         memory_gate.title_matches("what is my office wifi", "office wifi"))
    gate("an aspect word still names its subject title",
         memory_gate.title_matches("what is my office number", "office"))
    gate("a possessive relation matches its title",
         memory_gate.title_matches("what is my sister's name", "sister"))
    gate("a past or change question is a history question",
         memory_gate.history_question(
             "What was my last name before I changed it?"))
    gate("a present what-is question is not a history question",
         not memory_gate.history_question("what is my office"))
    gate("age 'how old' is not a history-of-value question",
         not memory_gate.history_question("How old was I when I moved?"))
    gate("an old object is not a replaced value",
         not memory_gate.history_question(
             "Where do I currently keep my old sneakers?"))
    gate("a noun description with 'previous' is not a history question",
         not memory_gate.history_question(
             "What company is Rachel, an old colleague from my previous "
             "company, currently working for?"))
    gate("a change clause is removed from the archive query",
         memory_gate.archive_query(
             "What was my last name before I changed it?")
         == "What was my last name")
    gate("an ordinary question is left as written",
         memory_gate.archive_query("what is my office") == "what is my office")


def arbitration():
    manifest = _manifest()
    try:
        # refused personal-history query, non-dominant route, archive answers
        eng = FakeEngine(answer=ANSWER, manifest=manifest)
        got = eng._memory_gate(
            "How many days did I spend driving?",
            tool="expenses", t={"name": "expenses"}, action="query",
            outcome="no_record")
        gate("a refused personal-history query hands off",
             isinstance(got, dict) and got.get("value") == "the blue bicycle",
             got)
        gate("the handoff says where it came from",
             isinstance(got, dict)
             and (got.get("handoff") or {}).get("from") == "expenses",
             got)

        # archive-memory questions ask the whole-archive memory reader first,
        # and a grounded answer from it is accepted
        eng = FakeEngine(answer=ANSWER, memory_answer=MEMORY_ANSWER,
                         manifest=manifest)
        got = eng._memory_gate(
            "What was my last name before I changed it?",
            tool="facts", t={"name": "facts"}, action="query",
            outcome="nonexistent")
        gate("archive memory is preferred when it grounds an answer",
             isinstance(got, dict) and got.get("value") == "Johnson", got)
        gate("the memory handoff keeps its provenance",
             isinstance(got, dict)
             and (got.get("handoff") or {}).get("from") == "facts", got)

        # when the memory reader has nothing, the ordinary docs lane is tried
        eng = FakeEngine(answer=ANSWER, memory_answer=None,
                         manifest=manifest)
        got = eng._memory_gate(
            "What did I say about the car?", outcome="no_tool")
        gate("the ordinary docs lane still answers after memory misses",
             isinstance(got, dict)
             and got.get("value") == "the blue bicycle", got)

        # no tool at all
        got = FakeEngine(answer=ANSWER, manifest=manifest)._memory_gate(
            "What did I say about the car?", outcome="no_tool")
        gate("a no-tool personal-history turn hands off",
             isinstance(got, dict) and got.get("handoff", {}).get("from")
             == "none", got)

        # a write is a command, not a history question
        gate("a failed write stays with its store",
             FakeEngine(answer=ANSWER, manifest=manifest)._memory_gate(
                 "Add milk to my shopping list", tool="shopping",
                 t=SHOPPING, action="create", outcome="no_record") is None)

        # a clear store command keeps its store's refusal
        gate("a dominant store command is not stolen",
             FakeEngine(answer=ANSWER, dominant=True,
                        manifest=manifest)._memory_gate(
                 "What is on my shopping list?", tool="shopping",
                 t=SHOPPING, action="query", outcome="nonexistent") is None)

        # no archive loaded and no manifest: nothing to hand off to
        gate("no archive means no handoff",
             FakeEngine(answer=ANSWER)._memory_gate(
                 "What did I say about the car?") is None)

        # the docs lane abstained: its silence is not an answer
        gate("an abstaining archive keeps the refusal",
             FakeEngine(answer=None, manifest=manifest)._memory_gate(
                 "What did I say about the car?") is None)

        # the docs lane's own policy refusal is not overridden
        gate("an access denial is not turned into an answer",
             FakeEngine(answer={"status": "abstain",
                                "reason": "access_denied"},
                        manifest=manifest)._memory_gate(
                 "What did I say about the car?") is None)

        # not a personal-history turn
        gate("a world question is not handed off",
             FakeEngine(answer=ANSWER, manifest=manifest)._memory_gate(
                 "What is the capital of France?") is None)

        # an outcome outside the refused set never triggers
        gate("an answered store is never pre-empted",
             FakeEngine(answer=ANSWER, manifest=manifest)._memory_gate(
                 "How many days did I spend driving?",
                 tool="expenses", t={"name": "expenses"},
                 action="query", outcome="done") is None)
    finally:
        os.unlink(manifest)


def synthetic_archive():
    """End to end: a personal question the record stores cannot place is
    answered from an ingested archive, and says it handed off.

    Skips - never fails - when this checkout has no organ binary or no
    rebar-mcp sibling: that is an integration gate, not a unit test.
    """
    organ_bin = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
        ROOT, "organ-rs", "target", "release", "rebar-organ")
    fastpath = os.environ.get("REBAR_FASTPATH_LIB") or os.path.join(
        ROOT, "core-rs", "target", "release", "librebar_core.so")
    if not os.path.exists(organ_bin) or not os.path.exists(fastpath):
        print("  SKIP synthetic archive: organ binary or fastpath missing")
        return
    home = os.environ.get("REBAR_MCP_HOME") or os.path.join(
        os.path.dirname(ROOT), "rebar-mcp")
    if not os.path.isdir(home):
        print("  SKIP synthetic archive: rebar-mcp checkout not present")
        return
    if home not in sys.path:
        sys.path.insert(0, home)
    try:
        from rebar_mcp_server import testing
    except Exception as exc:  # noqa: BLE001
        print("  SKIP synthetic archive: rebar-mcp not importable (%s)" % exc)
        return
    os.environ.setdefault("REBAR_ORGAN_RS_BIN", organ_bin)
    os.environ.setdefault("REBAR_FASTPATH_LIB", fastpath)
    data = tempfile.mkdtemp(prefix="mg_data_")
    corpus = tempfile.mkdtemp(prefix="mg_docs_")
    archive = tempfile.mkdtemp(prefix="mg_organ_")
    old_archive = os.environ.get("REBAR_ORGAN_RS_ARCHIVE")
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    try:
        with open(os.path.join(corpus, "notes.md"), "w",
                  encoding="utf-8") as fh:
            fh.write("# Personal notes\n\n"
                     "My bicycle is blue. I bought it in Lisbon in 2021.\n\n"
                     "My sister Ana lives in Porto and works as a nurse.\n")
        ctl = testing.engine_ctl(user="memory-gate", data=data)
        ing = ctl._docs_ingest(corpus)
        gate("the synthetic archive ingests", ing.get("status") == "done",
             ing)
        r = ctl.handle("where does my sister live?")
        gate("a store with no record hands the question to the archive",
             isinstance(r, dict) and r.get("tool") == "docs"
             and r.get("status") == "done", r)
        gate("the handoff keeps its provenance",
             isinstance(r, dict) and bool(r.get("handoff")), r)
        gate("the archive answer carries the evidence",
             isinstance(r, dict) and "porto" in str(r.get("value")).lower(), r)
    finally:
        if old_archive is None:
            os.environ.pop("REBAR_ORGAN_RS_ARCHIVE", None)
        else:
            os.environ["REBAR_ORGAN_RS_ARCHIVE"] = old_archive
        for path in (data, corpus, archive):
            shutil.rmtree(path, ignore_errors=True)


def main():
    print("memory gate")
    detection()
    store_naming()
    answer_shape()
    fact_attributes()
    arbitration()
    synthetic_archive()
    print("PASS %d FAIL %d" % (len(PASSES), len(FAILS)))
    if FAILS:
        print("FAILED: %s" % ", ".join(FAILS))
        return 1
    print("MEMORY-GATE-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
