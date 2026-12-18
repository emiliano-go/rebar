"""A record set is a list: list answers render as markdown tables.

The owner asked for any list as a table, with the columns named from the
records themselves - a one-item shopping list included, because "what do I
have" does not stop being a list when there is one thing on it. A
create/edit/delete confirmation is not a list and stays a sentence, and an
empty list keeps its honest wording.

Runs hermetically: REBAR_TOTEM off, throwaway data root, no docs archive.
"""
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
DATA = os.environ.get("REBAR_LIST_TABLE_TEST_DATA") \
    or os.path.join(tempfile.gettempdir(), "rebar_list_table_test")
shutil.rmtree(DATA, ignore_errors=True)
os.makedirs(DATA)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

ctl = tool_ctl.ToolCtl(user="alice", data=DATA)
render = rebar_api.render

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    if not ok:
        FAILS += 1
        print("FAIL %s: %s" % (name, detail))


def rows_of(text):
    return [ln for ln in text.splitlines() if ln.startswith("|")]


# 1. one row is still a list: a table, never the one-line sentence
render(ctl.handle("add milk to my shopping list"))
one = render(ctl.handle("what is on my shopping list"))
check("1-row list is a table",
      one.startswith("| Item | Saved since |") and "| Milk |" in one
      and "is on your shopping list" not in one, one)

# 2. three rows: a table whose columns are exactly the fields the rows hold
render(ctl.handle("add 2 tea to my shopping list"))
render(ctl.handle("add bread to my shopping list"))
three = render(ctl.handle("what is on my shopping list"))
check("3-row list is a table",
      three.splitlines()[0] == "| Item | Qty | Saved since |"
      and len(rows_of(three)) == 5, three)  # header + rule + 3 rows
check("a column no row has is not invented", "Bought" not in three, three)

# 3. a fresh store: an empty list keeps its honest wording, and a create is a
#    confirmation sentence, not a table
EMPTY = os.path.join(DATA, "empty")
os.makedirs(EMPTY)
ctl2 = tool_ctl.ToolCtl(user="alice", data=EMPTY)
empty = render(ctl2.handle("what is on my shopping list"))
check("empty list unchanged", empty == "I have nothing on record for that.",
      empty)
made = render(ctl2.handle("add 2 tea to my shopping list"))
check("create stays a sentence",
      "|" not in made and "Tea" in made and "shopping list" in made, made)

print("%d fail(s)" % FAILS)
print("LIST-TABLE-TEST-DONE")
sys.exit(1 if FAILS else 0)
