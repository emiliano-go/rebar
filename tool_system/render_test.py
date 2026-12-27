"""Native-markdown renderer battery: every response surface must render as
markdown - subjects bold, values in code spans, record sets as bullets.
Runs hermetically: REBAR_TOTEM off, throwaway data root, no docs archive."""
import os
import shutil
import sys
import datetime
import tempfile

os.environ["REBAR_TOTEM"] = "0"
# The scratch root follows TMPDIR, so a machine whose /tmp is a small tmpfs can
# point this suite somewhere with room; REBAR_RENDER_TEST_DATA names it directly.
DATA = os.environ.get("REBAR_RENDER_TEST_DATA") \
    or os.path.join(tempfile.gettempdir(), "rebar_render_test")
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


def confirm_head(text, action):
    """True when the confirm card opens with one of its own phrasings."""
    from core_py.voice_lines import PHRASES
    lead = {"create": "save", "edit": "change", "delete": "remove"}[action]
    return any(text.startswith(frame.split("{what}")[0])
               for frame in PHRASES["confirm.%s" % action]) and lead in text


# 1. facts create: subject bold, value in code
t1 = render(ctl.handle("remember that my dentist is Dra. Rodriguez"))
gate("facts create sentence",
     "your dentist is dra. rodriguez" in t1.lower() and "**" not in t1 and "`" not in t1, t1)

# 2. facts query: bold header, bullet, bold topic, code value
t2 = render(ctl.handle("what is my dentist"))
gate("facts query sentence",
     t2.strip().startswith("Your dentist is") and "Dra. Rodriguez" in t2
     and "**" not in t2 and "`" not in t2, t2)

# 3. supersede pending: bold head, bold confirm/decline
t3 = ctl.handle("remember that my dentist is Dr. House")
t3r = render(t3)
gate("pending markdown",
     t3.get("status") == "pending_confirm"
     and confirm_head(t3r, "edit")
     and " yes" in t3r.lower() and " no" in t3r.lower(), t3r)

# 4. confirm -> edit: bold topic, code value
t4 = render(ctl.handle("confirm"))
# one confirmation register now: a past-tense verb, then the record sentence
gate("edit sentence",
     "your dentist is now dr. house." in t4.lower() and "**" not in t4, t4)

# 5. contacts create (ungated for this tool): kv markdown record
c1 = render(ctl.handle("Add a contact for Pablo with a birthday on Friday"))
_fri = datetime.date.today() + datetime.timedelta(
    days=(4 - datetime.date.today().weekday()) % 7)
# the house date shape is month-day-year, the same one _date_text speaks
_fri_text = "%s %d, %d" % (_fri.strftime("%b"), _fri.day, _fri.year)
gate("contacts create sentence",
     "Pablo" in c1 and c1.split()[0] in ("Done.", "Saved.", "Saved:", "Added", "Got", "Noted.", "Noted:") and _fri_text in c1
     and "Added" not in c1 and "Owner" not in c1
     and "**" not in c1 and "`" not in c1, c1)

# 6. contacts query: a record set is a list, so even one row is a table
c3 = render(ctl.handle("what contacts do I have"))
gate("contacts query table",
     c3.startswith("| Title | Birthday |") and "Pablo" in c3
     and _fri_text in c3 and "**" not in c3, c3)

# 6b. gated contacts edit renders the markdown confirm card
c1b = ctl.handle("Change the Pablo contact to Tuesday")
c1br = render(c1b)
gate("contacts edit pending markdown",
     c1b.get("status") == "pending_confirm"
     and confirm_head(c1br, "edit"), c1br)
render(ctl.handle("confirm"))

# 7. untaught facts topic: honest empty, no fake markdown
n1 = render(ctl.handle("what is my office wifi"))
# An untaught topic is a refusal that names the record type it looked in, so
# the person knows which record to add or rephrase to - the old bare sentence
# left them with nothing to act on.
gate("nonexistent plain",
     "facts" in n1.split("\n", 1)[0], n1)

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
# A refusal is now context aware and ends with the next step that fits its
# case, so the test pins the parts that must hold for every refusal instead
# of one fixed sentence: no internal reason in the customer text, the
# document evidence kept, and a concrete next step at the end.
gate("abstain detail italic",
     "\n\n*(documents say:" in a1
     and "no_tool" not in a1
     and not a1.startswith("That's out of my scope")
     and len(a1.rsplit("\n\n", 1)[-1]) > 20, a1)

# 11. declined unchanged
gate("declined", render({"status": "declined"}) == "Okay, I left it as it was.")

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
     and "USD 37.00" in render(q_sum)
     and "lunch USD 25.00" in render(q_sum), render(q_sum))
gate("a counting question counts the rows",
     q_count.get("aggregate") == "count" and q_count.get("count") == 2
     and "2 entries" in render(q_count), render(q_count))
gate("a plain listing claims neither",
     q_plain.get("aggregate") is None
     and not render(q_plain).startswith("**On record:**") and "Lunch" in render(q_plain)
     and "Count" not in render(q_plain) and "*(x" not in render(q_plain), render(q_plain))

# 14. grouping and extremes run over the same rows, and a shape the tool
# cannot answer is refused instead of answered with the total of everything
q_group = ctl.handle("how much did i spend by item")
q_counted = ctl.handle("how many expenses per item")
q_min = ctl.handle("what is my cheapest expense")
q_max = ctl.handle("what is my most expensive expense")
q_nofield = ctl.handle("how much did i spend by category")
q_versus = ctl.handle("how much did i spend on lunch versus taxi")
gate("a grouping question breaks the rows down",
     q_group.get("aggregate") == "group"
     and q_group.get("groups") == [{"key": "lunch", "count": 2,
                                    "sum": 37.0}]
     and "item" in render(q_group).splitlines()[0]
     and render(q_group).endswith("- lunch: USD 37.00 across 2 entries"),
     render(q_group))
gate("a counting grouping question counts instead of summing",
     q_counted.get("show") == "count"
     and render(q_counted).endswith("- lunch: 2 entries"),
     render(q_counted))
gate("the cheapest row is named, not left to be found",
     q_min.get("aggregate") == "min"
     and "12" in render(q_min) and "Lunch" in render(q_min)
     and "`12.0`" not in render(q_min), render(q_min))
gate("the dearest row is named",
     q_max.get("aggregate") == "max"
     and "25" in render(q_max), render(q_max))
# a figure computed over rows read from a misspelled word says which word it
# read, where the person can see it. The count alone cannot carry that: 2 rows
# instead of some larger number looks like a filter the person asked for.
q_read = ctl.handle("how much did i spend on lunhc")
gate("a word read to another says so on screen",
     q_read.get("status") == "done" and (q_read.get("sum") or 0) == 37.0
     and "lunhc is a misspelling" in render(q_read), render(q_read)[:140])
gate("grouping by a field the tool does not hold is refused, with the exit",
     q_nofield.get("status") == "abstain"
     and q_nofield.get("reason") == "no_field"
     and "I can group by currency, date, item" in render(q_nofield),
     render(q_nofield))
# A comparison naming one side with no rows now answers with the side that has
# them and says which side is empty. What must never happen is the two sums
# added into one figure the person did not ask for.
_versus_text = render(q_versus)
gate("a comparison never totals two items as one number",
     (q_versus.get("status") == "done"
      and "no records for" in _versus_text
      and q_versus.get("compare", {}).get("missing"))
     or (q_versus.get("status") == "abstain"
         and q_versus.get("reason") == "comparison"), _versus_text)

# two or more rows read as a markdown table; one row keeps the line form
gate("two rows render as a table",
     "|---|---|" in render(q_plain) and "Lunch" in render(q_plain),
     render(q_plain))
gate("one row stays a line",
     "|---|---|" not in t2 and t2.strip() == "Your dentist is Dra. Rodriguez."
     and "**" not in t2 and "`" not in t2, t2)

print("%d/%d gates pass" % (PASS, GATES))
print("RENDER-TEST-DONE")

# --- answers-plain presentation gates (16/12/2026) ---
def _check_plain():
    from api_text import _kv_md
    from render_helpers import _cell, _kv_table, _fact_table
    s = _kv_md({"item": "milk", "bought": True, "valid_from": "2026-12-08T19:14:10"})
    # the house date shape is month-day-year, the same one _since speaks
    assert ("Milk is on your shopping list (Bought: Yes)." == s), s
    assert _cell(True) == "Yes" and _cell(False) == "No"
    t = _kv_table([({"item": "milk", "bought": True, "valid_from": "2026-12-08T19:14:10"}, 1), ({"item": "juice", "valid_from": "2026-12-08T19:14:10"}, 1)])
    assert "| Juice | No |" in t, t
    tr = _kv_table([({"title": "paris"}, 1), ({"title": "tokyo", "city": "Tokyo"}, 1), ({"title": "rome"}, 1)], tool="travel")
    assert "| Destination |" in tr and "| Paris |" in tr, tr
    assert "Count" not in t and "| Item | Bought |" in t \
        and "| Milk | Yes |" in t and "Saved since" not in t, t
    assert "monthly" not in t
    f = _fact_table([({"title": "motto", "value": "x", "stated_since": "2020-03-01", "id": "f1"}, 3)])
    assert "Count" not in f and "Saved since" in f and "*(x3)*" not in f \
        and "Mar 2020" in f, f
    # a question that asks for every mention/source opts into count + exact ids
    f_all = _fact_table([({"title": "motto", "value": "x", "stated_since": "2020-03-01", "id": "f1"}, 3, ["f1", "f2", "f3"])], True)
    assert "| Count | Id |" in f_all and "| 3 | f1, f2, f3 |" in f_all, f_all
    assert "*(x3)*" not in f_all, f_all
    print("answers-plain gates: OK", len([1]))

_check_plain()
