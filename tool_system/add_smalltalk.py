"""Add the data-driven small-talk section to tools_registry.json (one-shot)."""
import json
import rebartools.tool_ctl as tool_ctl

r = json.load(open(tool_ctl.REG))
STEER_FIND = ("Hi. I can look things up in your records, add or change them, and show "
              "where each answer came from. What do you need?")
STEER_HOW = "Ready when you are. What would you like to find?"
STEER_WHO = ("I'm Rebar. I keep your records on this machine, answer from them with the "
             "source shown, and make changes only when you confirm.")
STEER_CAN = ("I can search your records and answer with the source shown, add, change and "
             "look up things in your lists, expenses, meetings and more, and copy exact "
             "text. When you ask me to, I can also look things up on the web; nothing from "
             "the web is saved. I don't guess, and I don't write open-ended text.")
STEER_THANKS = "You're welcome. Anything else you need?"
STEER_BYE = "Goodbye. Everything stays on this machine."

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
