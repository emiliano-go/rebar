"""Native-markdown renderer battery: every response surface must render as
markdown - subjects bold, values in code spans, record sets as bullets.
Runs hermetically: REBAR_TOTEM off, throwaway data root, no docs archive."""
import os
import shutil
import sys

os.environ["REBAR_TOTEM"] = "0"
DATA = "/tmp/rebar_render_test"
shutil.rmtree(DATA, ignore_errors=True)
os.makedirs(DATA)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl
import rebar_api

R = tool_ctl.TOOL_REGISTRY if hasattr(tool_ctl, "TOOL_REGISTRY") else None
ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
render = rebar_api.render

GATES = 0
PASS = 0


def gate(name, ok, detail=""):
    global GATES, PASS
    GATES += 1
    if ok:
        PASS += 1
    else:
        print("FAIL %s: %s" % (name, detail))


# 1. facts create: subject bold, value in code
t1 = render(ctl.handle("remember that my dentist is Dra. Rodriguez"))
gate("facts create markdown",
     "**dentist**" in t1 and "`Dra. Rodriguez`" in t1, t1)

# 2. facts query: bold header, bullet, bold topic, code value
t2 = render(ctl.handle("what is my dentist"))
gate("facts query markdown",
     t2.startswith("**On record:**") and "- **dentist**: `Dra. Rodriguez`" in t2, t2)

# 3. supersede pending: bold head, bold confirm/decline
t3 = ctl.handle("remember that my dentist is Dr. House")
t3r = render(t3)
gate("pending markdown",
     t3.get("status") == "pending_confirm"
     and t3r.startswith("**I'm ready to update this:**")
     and "Reply **confirm**" in t3r and "**decline**" in t3r, t3r)

# 4. confirm -> edit: bold topic, code value
t4 = render(ctl.handle("confirm"))
gate("edit markdown",
     "Done - updated: your **dentist** is now `Dr. House`." in t4, t4)

# 5. contacts create (ungated for this tool): kv markdown record
c1 = render(ctl.handle("Add a contact for Pablo with a birthday on Friday"))
gate("contacts create markdown",
     "**birthday:** `2026-12-11`" in c1 and "**title:** `pablo`" in c1, c1)

# 6. contacts query: bullet kv lines
c3 = render(ctl.handle("what contacts do I have"))
gate("contacts query markdown",
     c3.startswith("**On record:**") and "- **birthday:** `2026-12-11`" in c3, c3)

# 6b. gated contacts edit renders the markdown confirm card
c1b = ctl.handle("Change the Pablo contact to Tuesday")
c1br = render(c1b)
gate("contacts edit pending markdown",
     c1b.get("status") == "pending_confirm"
     and c1br.startswith("**I'm ready to update this:**"), c1br)
render(ctl.handle("confirm"))

# 7. untaught facts topic: honest empty, no fake markdown
n1 = render(ctl.handle("what is my office wifi"))
gate("nonexistent plain",
     n1 == "I have nothing on record for that.", n1)

# 8. secret refused unchanged
s1 = render(ctl.handle("remember that my password is hunter2"))
gate("secret refused",
     "I don't store secrets" in s1 and "**" not in s1, s1)

# 9. docs conflict: bold head, italic sources
k1 = render({"status": "conflict", "tool": "docs",
             "value": "two values on record: 15/12/26 and 18/12/26",
             "source": ["delivery.md", "delivery-update.md"]})
gate("docs conflict markdown",
     k1.startswith("**Conflict on file:**") and "*delivery-update.md*" in k1, k1)

# 10. abstain with docs note: italic detail on its own line, plus the exit
a1 = render({"status": "abstain", "reason": "no_tool",
             "detail": "documents say: subject not in archive: color, mar, teapo"})
gate("abstain detail italic",
     a1.startswith("That's out of my scope - I don't have a tool for that.")
     and "\n\n*(documents say:" in a1
     and a1.endswith("Say **help** to see everything I can do, or "
                     "**search the web for it** to look it up online."), a1)

# 11. declined unchanged
gate("declined", render({"status": "declined"}) == "Declined - nothing was changed.")

# 12. determinism: two consecutive asks render identically
c4 = render(ctl.handle("what is my dentist"))
c5 = render(ctl.handle("what is my dentist"))
gate("render deterministic", c4 == c5 and "Dr. House" in c4)

# 13. the arithmetic follows the question over the same rows
render(ctl.handle("i spent 25 dollars on lunch on monday"))
render(ctl.handle("i spent 12 dollars on lunch on friday"))
q_sum = ctl.handle("how much did i spend in total")
q_count = ctl.handle("how many expenses do i have")
q_plain = ctl.handle("what expenses do i have")
gate("a spending question sums the rows",
     q_sum.get("aggregate") == "sum" and (q_sum.get("sum") or 0) == 37.0
     and render(q_sum).startswith("**Total: 37** across 2"), render(q_sum))
gate("a counting question counts the rows",
     q_count.get("aggregate") == "count" and q_count.get("count") == 2
     and render(q_count).startswith("**2 matching records:"), render(q_count))
gate("a plain listing claims neither",
     q_plain.get("aggregate") is None
     and render(q_plain).startswith("**On record:**"), render(q_plain))

print("%d/%d gates pass" % (PASS, GATES))
print("RENDER-TEST-DONE")
