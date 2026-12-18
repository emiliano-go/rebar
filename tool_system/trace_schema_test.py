"""Trace-document regression tests: the user-facing reasoning trace.

The flat event list is the pipeline's record; the document is that same
turn read at a person's altitude. These cases pin the properties a
transparent trace has to keep:

1. content  - goal, steps, evidence, uncertainty, verification, answer;
2. ordering - steps and the outline follow the events that happened;
3. failure  - an abstention is a result: high uncertainty, nothing
              verified, and an answer that says it declined;
4. citations - one deduplicated row per source, web kept distinct;
5. long traces - bounded, with the tail (the decision) kept and the
              dropped count stated;
6. privacy  - credentials, emails and another user's paths never ride
              out, while this user's own path survives;
7. honesty  - the trace says it is a decision record, never hidden
              chain-of-thought, and never invents a confidence;
8. readable text and backward compatibility - the old event lines still
              render, and the why-turn store keeps events beside the
              document that explains them.

Pure unit cases over trace_render: no checkpoint, no network.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import trace_render as T  # noqa: E402

fail = 0
def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1


def repair_events():
    return [
        {"step": "you", "text": "mark mlik as bought"},
        {"step": "route", "verdict": "shopping", "ms": 1},
        {"step": "doorman", "verdict": "abstain", "reason": "ambiguous"},
        {"step": "intent decoder", "verdict": "proposed",
         "proposal": "mark milk as bought", "confidence": 0.87},
        {"step": "contract", "verdict": "ok - shopping.mark_bought"},
        {"step": "copy gate",
         "verdict": "ok - the proposal only echoes your words"},
        {"step": "replay", "verdict": "pending_confirm - shopping.edit"},
        {"step": "doorman", "verdict": "pending_confirm",
         "tool": "shopping", "action": "edit"},
    ]


R = {"status": "pending_confirm", "tool": "shopping", "action": "edit",
     "ask": "which milk?",
     "evidence": [{"tool": "databases",
                   "path": "data/users/default/shopping.json"}]}
UI = [{"kind": "cite", "label": "shopping.json",
       "path": "data/users/default/shopping.json"},
      {"kind": "button", "label": "Confirm", "send": "confirm"}]

doc = T.build_trace_document(repair_events(), R, "mark mlik as bought", UI,
                             user="default")

# 1. content
chk("schema is versioned", doc.get("schema") == T.TRACE_SCHEMA)
chk("goal is the user's own message",
    doc["goal"]["text"] == "mark mlik as bought")
chk("goal attributes what it understood",
    doc["goal"]["understood_as"] == "shopping - edit"
    and "recorded verdicts" in doc["goal"]["basis"])
chk("every event became an ordered step",
    [s["step"] for s in doc["steps"]]
    == [e["step"] for e in repair_events()])
chk("steps carry index, label and status",
    doc["steps"][0]["index"] == 1
    and doc["steps"][1]["label"] == "Route"
    and doc["steps"][1]["status"] == "done"
    and doc["steps"][2]["status"] == "blocked"
    and doc["steps"][-1]["status"] == "waiting")
chk("verification says what ran, and that it was gated",
    doc["verification"]["outcome"] == "gated"
    and "copy gate" in doc["verification"]["detail"])
chk("answer states the outcome and links to it",
    doc["answer"]["status"] == "pending_confirm"
    and doc["answer"]["anchor"] == "rebar-answer")
chk("outline is the high-level path in order",
    [o["label"] for o in doc["outline"]]
    == ["read your message", "route to a tool", "repair the phrasing",
        "check the repair", "act on it", "answer or ask"])
chk("assumptions are the ones the events support",
    any("copy gate" in a for a in doc["assumptions"])
    and any("until you confirm" in a for a in doc["assumptions"]))

# 2. ordering: the document never reorders the pipeline
chk("step indices are 1..n in event order",
    [s["index"] for s in doc["steps"]]
    == list(range(1, len(repair_events()) + 1)))
chk("the doorman closes the path",
    doc["steps"][-1]["step"] == "doorman")

# 3. failure / abstention
abs_events = [
    {"step": "you", "text": "book a flight"},
    {"step": "route", "verdict": "no record tool matched"},
    {"step": "doorman", "verdict": "abstain", "reason": "no_tool"},
]
abs_doc = T.build_trace_document(
    abs_events, {"status": "abstain", "reason": "no_tool",
                 "ask": "which tool did you mean?"}, "book a flight")
chk("abstention is high uncertainty, measured",
    abs_doc["uncertainty"]["level"] == "high"
    and abs_doc["uncertainty"]["basis"] == "measured")
chk("abstention verifies nothing and says so",
    abs_doc["verification"]["outcome"] == "not_run"
    and "abstained" in abs_doc["verification"]["detail"])
chk("abstention answer names the reason and the question",
    abs_doc["answer"]["status"] == "abstain"
    and "no_tool" in abs_doc["answer"]["summary"]
    and "which tool" in abs_doc["answer"]["summary"])
chk("a route that matched nothing is blocked, not done",
    abs_doc["steps"][1]["status"] == "blocked")

# 4. citations
cite_doc = T.build_trace_document(
    [{"step": "you", "text": "what did i spend"},
     {"step": "doorman", "verdict": "done", "tool": "shopping"}],
    {"status": "done", "tool": "shopping",
     "evidence": [{"tool": "databases",
                   "path": "data/users/default/shopping.json"},
                  {"label": "receipt", "url": "https://example.com/r/1"}]},
    "what did i spend",
    [{"kind": "cite", "label": "shopping.json",
      "path": "data/users/default/shopping.json"}], user="default")
chk("one row per source, not one per view",
    len(cite_doc["evidence"]) == 2
    and cite_doc["evidence"][0]["kind"] == "file")
chk("web evidence stays distinct",
    cite_doc["evidence"][1]["kind"] == "web"
    and cite_doc["evidence"][1]["ref"] == "https://example.com/r/1")
chk("non-cite affordances are not evidence",
    all(e["kind"] != "button" for e in cite_doc["evidence"]))

# 5. long trace: bounded, tail kept, count stated
long_events = [{"step": "s%d" % i, "verdict": "ok %d" % i}
               for i in range(100)]
long_events[-1] = {"step": "doorman", "verdict": "done", "tool": "docs"}
long_doc = T.build_trace_document(long_events, {"status": "done"})
chk("long trace is capped", len(long_doc["steps"]) == T.MAX_STEPS)
chk("the decision at the tail is kept",
    long_doc["steps"][-1]["step"] == "doorman"
    and long_doc["steps"][-1]["summary"] == "done")
chk("the dropped middle is counted and named",
    long_doc["omitted_steps"] == 100 - T.MAX_STEPS
    and "omitted" in long_doc["omitted_note"])

# 6. privacy: no secret or other user's data rides out
leaky = [
    {"step": "you", "text": "use sk-abc123456789 and ghp_abcdefghijklmnop"},
    {"step": "doorman", "verdict": "done",
     "detail": "Authorization: Bearer abc.def.ghi password=hunter2",
     "note": "contact ada@example.org"},
    {"step": "replay",
     "verdict": "read data/users/alice/private/notes.txt and "
                "data/users/default/shopping.json"},
]
leak_doc = T.build_trace_document(leaky, {"status": "done"}, "hi",
                                 user="default")
blob = json.dumps(leak_doc)
chk("api key shapes are redacted",
    "sk-abc123456789" not in blob and "ghp_abcdefghijklmnop" not in blob)
chk("bearer and password values are redacted",
    "abc.def.ghi" not in blob and "hunter2" not in blob)
chk("emails are redacted", "ada@example.org" not in blob)
chk("another user's path is redacted",
    "alice" not in blob and "[another user]" in blob)
chk("this user's own path survives",
    "data/users/default/shopping.json" in blob)

# 7. honesty: a record, not hidden reasoning, and no invented confidence
chk("about disclaims hidden computation",
    "not a transcript of hidden model computation" in doc["about"])
chk("no field claims a hidden thought",
    not any(k in doc for k in ("chain_of_thought", "thoughts",
                              "hidden_reasoning", "internal_monologue")))
plain = T.build_trace_document(
    [{"step": "you", "text": "list my notes"},
     {"step": "doorman", "verdict": "done", "tool": "docs"}],
    {"status": "done", "tool": "docs"})
chk("an unscored turn reports unknown, not a fake low",
    plain["uncertainty"]["level"] == "unknown"
    and plain["uncertainty"]["basis"] == "not_measured")
chk("a low proposal score is reported as measured",
    doc["uncertainty"]["basis"] == "measured"
    and "0.87" in doc["uncertainty"]["reason"])

# 8. readable text + backward compatibility
txt = T.format_trace(repair_events(), doc)
chk("readable trace leads with the goal",
    "Goal: mark mlik as bought" in txt and "Read as: shopping - edit" in txt)
chk("readable trace keeps the old numbered lines",
    "you said:" in txt and "doorman:" in txt
    and "intent decoder:" in txt and "copy gate:" in txt
    and "replay:" in txt)
chk("readable trace closes with verification and uncertainty",
    "Verification: gated" in txt and "Uncertainty: medium" in txt)
chk("readable trace carries the honesty footer",
    T.TRACE_FOOTER in txt)
chk("events alone still render (old callers)",
    "you said:" in T.format_trace(repair_events()))
T.LAST_TRACE.set_user("default")
T.LAST_TRACE["events"] = repair_events()
T.LAST_TRACE["document"] = doc
chk("the why-turn reads the document beside its events",
    "Goal: mark mlik as bought" in T.format_trace())
T.LAST_TRACE.set_user("someone-else")
chk("another user never sees this trace",
    "Nothing to explain yet" in T.format_trace())
T.LAST_TRACE.set_user("default")
T.LAST_TRACE["events"] = []
T.LAST_TRACE["document"] = None
chk("empty state is honest, not an empty list",
    "Nothing to explain yet" in T.format_trace())

# the payload is JSON by construction: the fence must serialize it
round_trip = json.loads(json.dumps(doc))
chk("document round-trips through the trace fence", round_trip == doc)

print("TRACE-SCHEMA-TEST %s"
      % ("PASS" if fail == 0 else "FAIL (fail=%d)" % fail))
sys.exit(0 if fail == 0 else 1)
