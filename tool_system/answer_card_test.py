"""Spotlight-style answer cards, wrapper stripping and 1-click handoff.

Everything here is synthetic and gold-blind: a card is asserted on made-up
answers with made-up sources, and the handoff is asserted as an *offer*
(a chip with a prompt), never as a model call.  The negative space matters as
much as the positive one - a clean one-line answer is returned unchanged, an
abstention's reason is never re-worded, and a handoff prompt never contains
evidence the caller did not pass.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core_py import answer_render as R  # noqa: E402
from core_py import offers  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def has(name, haystack, needle):
    check(name, needle in haystack, True)


# ---- wrappers ------------------------------------------------------------
ARCHIVE = ("## 04 User (2023/04/10 10:00)\n\n"
           "The answer is 42.\n\n"
           "From: s000.md > Session answer_1 - 2023/04/10 > 04 User")
check("the archive envelope is stripped", R.strip_internal_wrappers(ARCHIVE),
      "The answer is 42.")
check("stripping is idempotent",
      R.strip_internal_wrappers(R.strip_internal_wrappers(ARCHIVE)),
      R.strip_internal_wrappers(ARCHIVE))
check("a clean answer is unchanged", R.strip_internal_wrappers("42"), "42")
check("a session stamp is stripped",
      R.strip_internal_wrappers("42 [rebar-session:abc-123]"), "42")
check("a leaked trace fence is stripped",
      R.strip_internal_wrappers("42\n\n```rebar-trace\n{\"events\": []}\n```"),
      "42")
check("a trace scaffold tail is stripped",
      R.strip_internal_wrappers("42\n\n--- trace: route -> doorman\n"
                                "--- ui: [{\"kind\": \"cite\"}]"),
      "42")
check("an assistant header is stripped too",
      R.strip_internal_wrappers("### Assistant (turn 3)\n\nhello"), "hello")
# The envelope carries provenance: it leaves the text, not the answer's record.
check("the From tail is a source",
      [s.ref for s in R.sources_from_text(ARCHIVE)], ["s000.md"])
check("the From tail's detail is kept",
      R.sources_from_text(ARCHIVE)[0].detail,
      "Session answer_1 - 2023/04/10 > 04 User")

# ---- sources -------------------------------------------------------------
SRC = R.sources_from_text(
    "See [the docs](https://example.com/docs) and `core_py/offers.py:21-40`.")
check("a markdown link and a file line are sources",
      [(s.kind, s.ref, s.line, s.end_line) for s in SRC],
      [("web", "https://example.com/docs", None, None),
       ("file", "core_py/offers.py", 21, 40)])
check("a file source links to its line anchor",
      SRC[1].markdown(), "[core_py/offers.py:21-40](core_py/offers.py#L21-L40)")
check("a web source keeps its label",
      SRC[0].markdown(), "[the docs](https://example.com/docs)")
check("duplicate sources are one row",
      R.sources_from_text("https://a.example/x https://a.example/x")[0].ref,
      "https://a.example/x")
check("a bare file mention is not a citation",
      R.sources_from_text("I edited offers.py today"), ())
RESULT = {"status": "done", "tool": "docs",
          "evidence": [{"path": "notes/plan.md", "label": "plan", "line": 7},
                       "https://example.com/a"]}
check("result evidence becomes sources",
      [(s.ref, s.line) for s in R.sources_from_result(RESULT)],
      [("notes/plan.md", 7), ("https://example.com/a", None)])
check("a computed value is not a source",
      R.sources_from_result({"status": "done", "tool": "calculator",
                             "result": "4", "value": "2 + 2 = 4"}), ())

# ---- cards ---------------------------------------------------------------
ANSWER = ("Argentina won the 2022 FIFA World Cup, beating France in the final."
          "\n\n*Fetched live from the web; nothing was recorded.*")
CARD = R.build_card(ANSWER, {"status": "done", "tool": "web",
                             "source": "https://example.com/wc"},
                    "world cup 2022 winner")
MD = R.render_card(CARD)
has("the lead is the first block", MD,
    "Argentina won the 2022 FIFA World Cup, beating France in the final.")
has("details have their label", MD, "**Details**")
has("sources have their label", MD, "**Sources**")
has("the source is a link", MD, "[example.com](https://example.com/wc)")
has("next chips are one line", MD, "**Next:** `")
check("a card has at most two chips", len(CARD.next) <= R.MAX_CARD_NEXT, True)
check("a one-line answer with no source stays as it is",
      R.answer_card("2 + 2 = 4", {"status": "done", "tool": "calculator"},
                    "what is 2 + 2"), "2 + 2 = 4")
check("a rendered card is not carded again",
      R.answer_card(MD, {"status": "done", "tool": "web"},
                    "world cup 2022 winner"), MD)

# An abstention is the reason verbatim, plus explicit recovery - never a
# re-worded reason and never an invented answer.
ABSTAIN = ("I can't do that one here.\n\n"
           "I can search online for it - want me to?")
A = R.build_card(ABSTAIN, {"status": "abstain", "reason": "no_tool",
                          "ask": "explain quantum entanglement"},
                 "explain quantum entanglement")
check("an abstention's reason is kept verbatim", A.lead, ABSTAIN)
check("an abstention's code is kept", A.reason, "no_tool")
has("an abstention offers the web recovery",
    R.render_card(A), "`Search the web`")
has("an abstention offers the handoff",
    R.render_card(A), "`Explain with a model`")
check("an abstention's card renders its sections",
      [line for line in R.render_card(A).splitlines() if line.startswith("**")],
      ["**Next:** `Search the web` \u00b7 `Explain with a model`"])
# A build path inside an error reason is not where the answer came from.
B = R.build_card("The archive is unavailable (organ-rs/Cargo.toml).",
                 {"status": "abstain", "reason": "archive_unavailable"})
check("a path in an abstain reason is not a source", B.sources, ())
check("an unavailable archive offers a handoff",
      [chip.kind for chip in B.next], ["next", "handoff"])

# ---- handoff detection ---------------------------------------------------
check("a creative request needs a handoff",
      R.needs_handoff({"status": "abstain", "reason": "no_tool"},
                      question="tell me a joke about cats"), True)
check("an explanation needs a handoff",
      R.needs_handoff({"status": "abstain", "reason": "no_record"},
                      question="explain this error"), True)
check("a calculator answer does not",
      R.needs_handoff({"status": "done", "tool": "calculator"},
                      text="2 + 2 = 4", question="what is 2 + 2"), False)
check("a sourced web answer does not",
      R.needs_handoff({"status": "done", "tool": "web",
                       "source": "https://example.com/x"},
                      text="a fact", question="what happened"), False)
check("an unsourced explanation does",
      R.needs_handoff({"status": "done", "tool": "help"},
                      text="Some prose.", question="explain this"), True)
check("a record lookup does not",
      R.needs_handoff({"status": "done", "tool": "meetings"},
                      text="Next meeting: Friday.", question="when is my meeting"),
      False)

CHIP = R.handoff_chip("explain quantum entanglement",
                      [R.Source("a.md", "a.md", 3), "b.py has the parser"],
                      answer="I can't do that here.", reason="no_tool")
has("the handoff prompt carries the question", CHIP.send,
    "Question: explain quantum entanglement")
has("the handoff prompt carries the evidence", CHIP.send, "a.md:3")
has("the handoff prompt carries the excerpt", CHIP.send,
    'b.py has the parser')
has("the handoff prompt carries the local answer", CHIP.send,
    "What I could find locally: I can't do that here.")
has("the handoff prompt forbids filling gaps", CHIP.send,
    "say what is missing instead of guessing")
check("the handoff is a chip, not a call", CHIP.kind, "handoff")
check("a handoff with no evidence is still explicit",
      R.handoff_chip("explain X").kind, "handoff")
check("a handoff with nothing to say is not offered",
      R.handoff_chip(""), None)
check("the prompt is bounded",
      len(R.handoff_prompt("q", ["x" * 5000])) <= R.MAX_HANDOFF_PROMPT, True)
check("unprovided evidence never appears",
      "secret" in R.handoff_prompt("q", ["a.md"]), False)

# ---- affordances and offers ---------------------------------------------
AFF = R.card_affordances(A)
check("every chip is an affordance",
      [item["kind"] for item in AFF], ["next", "handoff"])
check("a handoff affordance carries its prompt",
      AFF[1]["prompt"], AFF[1]["send"])
check("a next affordance carries its send",
      AFF[0]["send"], "web")
check("no card has no affordances", R.card_affordances(None), [])
check("offers are contextual",
      [entry["send"] for entry in offers.next_offers(["abstain"])],
      ["web"])
check("offers honour their limit",
      len(offers.next_offers(["answer", "code", "has_sources"], limit=2)), 2)
check("an unknown context offers nothing", offers.next_offers(["zzz"]), [])
check("typed commands still resolve", offers.typed_command("look it up"),
      "web")

print("ANSWER-CARD-TEST-DONE %s" % ("PASS" if not fail else "FAIL"))
sys.exit(1 if fail else 0)
