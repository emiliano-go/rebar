"""help/status model suite: onboarding phrases, non-hijack anchors,
status correctness, renderer cards. Run with the venv python (the docs
gates need the consumer model).

Env: REBAR_TOTEM=0 (hermetic), isolated data root.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

import rebartools.tool_ctl as tool_ctl
import rebar_api

ROOT = tempfile.mkdtemp(prefix="rebar_help_test_")
FOLDER = os.path.join(ROOT, "docs")
os.makedirs(FOLDER, exist_ok=True)
with open(os.path.join(FOLDER, "meeting-notes.md"), "w") as fh:
    fh.write("### meeting-notes.md (text)\nDental checkup is on 09/12/26 at 10:00.\n")
with open(os.path.join(FOLDER, "noise.md"), "w") as fh:
    fh.write("### noise.md (text)\nThe window is clean.\n")

PASS = FAIL = 0
def gate(name, ok, info=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, info))

alice = tool_ctl.ToolCtl(user="alice", data=ROOT)

# ---- H1: the card itself ----
r = alice.handle("help")
gate("H1a help returns the card",
     r.get("status") == "done" and r.get("tool") == "help"
     and r.get("action") == "card", str(r)[:150])
card = r.get("card") or []
secs = {c.get("section") for c in card}
gate("H1b card teaches by example",
     {"personal facts", "documents", "scaffold a whole app",
      "tools", "confirm gate"} <= secs, str(secs))
ex = " ".join(c.get("example", "") for c in card)
gate("H1c examples are the canonical grammar",
     "remember that my" in ex and "read the documents in" in ex
     and ex.count("scaffold") >= 1, ex[:200])
names = [n for c in card if c.get("names") for n in c["names"]]
reg_names = [t["name"] for t in alice.registry["tools"]]
gate("H1d tool list is registry-driven", names == reg_names,
     "%s vs %s" % (names, reg_names))

# ---- H2: phrase coverage ----
for p in ["commands", "capabilities", "how do i use you",
          "show me what you can do", "what can you do",
          "help me get started", "what are your commands"]:
    r2 = alice.handle(p)
    gate("H2 '%s' -> help" % p,
         r2.get("tool") == "help" and r2.get("status") == "done",
         str(r2)[:120])

# ---- H3: anchored - real requests must not be hijacked ----
r3a = alice.handle("help me move the piano")
gate("H3a 'help me move the piano' not hijacked",
     r3a.get("tool") != "help" and r3a.get("tool") != "status",
     str(r3a)[:120])
r3b = alice.handle("what do you do with the receipts")
gate("H3b 'what do you do with...' not hijacked",
     r3b.get("tool") != "help", str(r3b)[:120])
r3c = alice.handle("getting started with docker took me a while")
gate("H3c mid-sentence 'getting started' not hijacked",
     r3c.get("tool") != "help", str(r3c)[:120])
r3d = alice.handle("status of the plan")
gate("H3d 'status of the plan' stays the plan model",
     r3d.get("tool") != "status", str(r3d)[:120])

# ---- H4/H5: status without an archive ----
r4 = alice.handle("status")
gate("H4a status returns the card",
     r4.get("status") == "done" and r4.get("tool") == "status"
     and r4.get("user") == "alice", str(r4)[:150])
gate("H4b counts cover every registered tool",
     set((r4.get("counts") or {}).keys()) == set(reg_names),
     str(r4.get("counts"))[:150])
gate("H5 no docs key when nothing is loaded", "docs" not in r4,
     str(r4.get("docs")))
gate("H5b no pending when nothing is pending", "pending" not in r4,
     str(r4.get("pending")))

# ---- H6: ingest, then status sees the archive ----
r6 = alice.handle("read the documents in %s" % FOLDER)
gate("H6a ingest works", r6.get("status") == "done"
     and r6.get("files", 0) == 2, str(r6)[:150])
r6b = alice.handle("what is loaded")
gate("H6b 'what is loaded' -> status with the archive",
     r6b.get("tool") == "status" and (r6b.get("docs") or {}).get("files") == 2
     and (r6b.get("docs") or {}).get("source") == FOLDER, str(r6b)[:200])
gate("H6c 'whats loaded' apostrophe-free variant works",
     alice.handle("whats loaded").get("tool") == "status", "")
r6d = alice.handle("what do you know about me")
gate("H6d 'what do you know about me' -> status",
     r6d.get("tool") == "status", str(r6d)[:120])
gate("H6e 'help?' with its question mark still opens the card",
     alice.handle("help?").get("tool") == "help", "")
gate("H6f 'status?' with its question mark still shows status",
     alice.handle("status?").get("tool") == "status", "")
gate("H6g 'what do you know about me?' keeps its question mark",
     alice.handle("what do you know about me?").get("tool") == "status", "")

# ---- H7: docs questions still answer with the archive loaded ----
r7 = alice.handle("when is the dental checkup")
gate("H7 docs question answers from the archive",
     r7.get("status") == "done" and r7.get("tool") == "docs",
     str(r7)[:150])
r7b = alice.handle("what do you know about the window")
gate("H7b 'what do you know about X' still routes to docs, not status",
     r7b.get("tool") != "status"
     and ("documents say" in (r7b.get("detail") or "")
          or r7b.get("tool") == "docs"),
     str(r7b)[:150])

# ---- H8: pending shows in status ----
alice.handle("remember that my sister is Ana")
alice.handle("remember that my sister is Bea")
r8 = alice.handle("status")
gate("H8 status reports the pending confirm",
     r8.get("pending") == "facts edit", str(r8.get("pending")))
r8b = alice.handle("what am i about to change")
gate("H8a asking what is pending shows the card and keeps the gate",
     r8b.get("tool") == "status" and r8b.get("pending") == "facts edit"
     and bool(alice.pending), str(r8b)[:200])
gate("H8b bare confirm still clears it (gate precedence)",
     alice.handle("confirm").get("status") == "done", "")

# ---- H9: renderer ----
txt = rebar_api.render(alice.handle("help"))
gate("H9a help card renders with commands in backticks",
     "`remember that my sister is Maria`" in txt and "tools:" in txt,
     txt[:200])
stxt = rebar_api.render(alice.handle("status"))
gate("H9b status renders loaded archive + counts",
     "Documents loaded" in stxt and "facts 1" in stxt
     and "Pending confirm: none." in stxt, stxt[:300])
ftxt = rebar_api.render(alice.handle("what color is the teapot on mars"))
gate("H9c no_tool refusal points at help",
     "Say **help**" in ftxt, ftxt[:200])

# ---- H10: cross-user isolation ----
bob = tool_ctl.ToolCtl(user="bob", data=ROOT)
r10 = bob.handle("status")
gate("H10 bob sees zero counts and no archive",
     all(v == 0 for v in (r10.get("counts") or {}).values())
     and "docs" not in r10, str(r10)[:200])

# ---- H11: facts still teach after the model exists ----
r11 = bob.handle("remember that my brother is Luke")
gate("H11 facts phrase unaffected",
     r11.get("status") == "done" and r11.get("tool") == "facts",
     str(r11)[:150])

print("HELP-TEST-DONE %d pass, %d fail" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
