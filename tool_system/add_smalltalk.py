"""Add the data-driven small-talk section to tools_registry.json (one-shot)."""
import json
import rebartools.tool_ctl as tool_ctl

r = json.load(open(tool_ctl.REG))
STEER_FIND = ("Hello. I am the local recall engine - I search your archives, answer "
              "questions with exact sources, and run actions on your records. "
              "What should I find?")
STEER_HOW = ("All systems nominal: retrieval, archives and tool actions are online. "
             "Point me at something to find.")
STEER_WHO = ("A deterministic local engine - REBAR's recall and tool layer. I answer "
             "only from your archives with provenance; I do not generate open-ended prose.")
STEER_CAN = ("I can: search your archives and answer with exact sources; create, edit "
             "and query records in 14 registered tools (destructive actions need a bare "
             "confirm); copy exact text; refuse what is not attested. I do not: summarize, "
             "rewrite, or chat open-endedly.")
STEER_THANKS = "Anytime. Next search?"
STEER_BYE = "Goodbye. Everything stays local."

if "smalltalk" not in r:
    r["smalltalk"] = {}
r["smalltalk"].update({
    "hi": STEER_FIND, "hello": STEER_FIND, "hey": STEER_FIND,
    "good morning": STEER_FIND, "good afternoon": STEER_FIND, "good evening": STEER_FIND,
    "yo": STEER_FIND,
    "how are you": STEER_HOW, "how are you doing": STEER_HOW, "how is it going": STEER_HOW,
    "hows it going": STEER_HOW, "how are things": STEER_HOW, "whats up": STEER_HOW,
    "who are you": STEER_WHO, "what are you": STEER_WHO,
    "what can you do": STEER_CAN, "what can you help with": STEER_CAN,
    "what can i ask you": STEER_CAN,
    "thanks": STEER_THANKS, "thank you": STEER_THANKS, "much appreciated": STEER_THANKS,
    "bye": STEER_BYE, "goodbye": STEER_BYE,
})
json.dump(r, open(tool_ctl.REG, "w"), indent=1)
print("registry keys:", list(r.keys()), "| smalltalk phrases:", len(r["smalltalk"]))
