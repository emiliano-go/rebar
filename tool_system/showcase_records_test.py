"""Record-level regressions from the showcase review.

Each gate pins one reviewed answer that was wrong: where an on-hand figure
came from, a create that wrote the same record twice, a fact read as a raw
"topic: value" line, a trip table with blank cities, a subscription's stale
renewal, a spend total without its currency (or answered by an uploaded
file), a compound request that only showed half of what it did, and a
comparison laid out so it is hard to read.

Runs hermetically: REBAR_TOTEM off, throwaway data root under TMPDIR.

Run: python3 tool_system/showcase_records_test.py
Exit 0 = all gates pass.
"""
import datetime
import os
import re
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
DATA = os.environ.get("REBAR_SHOWCASE_TEST_DATA") \
    or os.path.join(tempfile.gettempdir(), "rebar_showcase_records_test")
shutil.rmtree(DATA, ignore_errors=True)
os.makedirs(DATA)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402
import render_helpers  # noqa: E402
from core_py.shared_words import base_date, next_renewal  # noqa: E402

FAILS = 0


def gate(name, ok, detail=""):
    global FAILS
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(detail)[:300]))
    if not ok:
        FAILS += 1


def store(sub):
    return tool_ctl.ToolCtl(user="alice", data=os.path.join(DATA, sub))


def render(ctl, text):
    return rebar_api.render(ctl.handle(text))


# --- 1. an on-hand quantity says which list it came from ------------------
ctl = store("onhand")
render(ctl, "add 2 tea to my shopping list")
r = ctl.handle("how many tea do i have")
gate("on-hand with a quantity names the shopping list",
     r.get("on_hand_reply") == "You have 2 tea on your shopping list.",
     r.get("on_hand_reply"))
render(ctl, "add milk to my shopping list")
r = ctl.handle("how much milk do i have")
gate("on-hand without a quantity keeps saying the list",
     "on your shopping list" in (r.get("on_hand_reply") or "")
     and "no quantity" in (r.get("on_hand_reply") or ""),
     r.get("on_hand_reply"))

# --- 2. an exact duplicate create is said, not written twice --------------
ctl = store("dupes")
ctl.handle("add a contact for Pablo in Montevideo")
second = ctl.handle("add a contact for Pablo in Montevideo")
gate("the same contact twice is a duplicate",
     second.get("duplicate") is True and len(ctl._load("contacts")) == 1,
     (second.get("duplicate"), len(ctl._load("contacts"))))
second_txt = render(ctl, "add a contact for Pablo in Montevideo")
gate("the duplicate answer says it was already saved",
     second_txt.startswith("Already saved:") and "added twice" in second_txt,
     second_txt)
third = ctl.handle("add a contact for Pablo in Berlin")
gate("a changed field still creates a distinct record",
     third.get("status") == "done" and not third.get("duplicate")
     and len(ctl._load("contacts")) == 2,
     (third.get("status"), third.get("duplicate"),
      len(ctl._load("contacts"))))
ctl.handle("add a contact for Ana Silva")
again = ctl.handle("add a contact for Ana Silva")
gate("a same full name twice is a duplicate",
     again.get("duplicate") is True, again.get("duplicate"))
other = ctl.handle("add a contact for Ana Costa")
gate("a different last name is a distinct person",
     other.get("status") == "done" and not other.get("duplicate")
     and {"ana silva", "ana costa"} <= {r.get("title")
                                       for r in ctl._load("contacts")},
     ctl._load("contacts"))
ctl.handle("schedule a meeting with Mia on tuesday at 9am")
dup_meeting = ctl.handle("schedule a meeting with Mia on tuesday at 9am")
gate("the same meeting twice is a duplicate",
     dup_meeting.get("duplicate") is True
     and len(ctl._load("meetings")) == 1,
     (dup_meeting.get("duplicate"), len(ctl._load("meetings"))))
ctl.handle("schedule a meeting with Mia on tuesday at 10am")
gate("a meeting at another time is distinct",
     len(ctl._load("meetings")) == 2, len(ctl._load("meetings")))

# --- 3. a fact reads as a sentence, not "topic: value" --------------------
ctl = store("facts")
ctl.handle("remember that my motto is ship it")
txt = render(ctl, "what is my motto")
gate("a fact answers as a sentence with a capitalised value",
     txt.strip() == "Your motto is: Ship It.", txt)
ctl.handle("remember that my dentist is Dr. House")
txt = render(ctl, "what is my dentist")
gate("a value with its own capitals keeps them",
     txt.strip() == "Your dentist is: Dr. House.", txt)

# --- 4. a trip table has a city that makes sense --------------------------
ctl = store("trips")
for line in ("add a trip to Paris", "add a trip to Rome",
             "add a trip to Tokyo in Tokyo"):
    ctl.handle(line)
txt = render(ctl, "what trips do i have")
gate("a trip without a stored city shows its title as the city",
     "| Paris |" in txt and "| Rome |" in txt, txt)
gate("a City column that only repeats Title is dropped",
     "City" not in txt and "Tokyo | Tokyo" not in txt, txt)
ctl.do_create("travel", {"title": "Japan", "city": "Kyoto"})
txt = render(ctl, "what trips do i have")
gate("a real city keeps the column, and missing cities fall back",
     "| City |" in txt and "| Japan | Kyoto |" in txt
     and "| Paris | Paris |" in txt, txt)

# --- 5. subscriptions show the NEXT renewal, and keep currencies apart ---
ctl = store("subs")
ctl.do_create("subscriptions", {"title": "netflix", "amount": 15,
                                "currency": "USD", "renewal": "2020-01-15"})
ctl.do_create("subscriptions", {"title": "spotify", "amount": 10,
                                "currency": "EUR", "renewal": "2020-01-15"})
txt = render(ctl, "what subscriptions do i have")
gate("the column is named Next renewal",
     "| Next renewal |" in txt, txt)
gate("USD and EUR are shown separately, never added together",
     "USD 15.00" in txt and "EUR 10.00" in txt and "25.00" not in txt, txt)
dates = re.findall(r"\| ([A-Z][a-z]{2} \d{1,2}, \d{4}) \|", txt)
gate("a stale renewal is rolled forward for every row",
     len(dates) == 2 and all(
         datetime.date.fromisoformat(
             datetime.datetime.strptime(d, "%b %d, %Y").date().isoformat())
         >= base_date() for d in dates), dates)
gate("the stored anchor is not rewritten",
     all(r.get("renewal") == "2020-01-15"
         for r in ctl._load("subscriptions")), ctl._load("subscriptions"))
one = render(ctl, "what is my netflix subscription")
gate("a single subscription answer also says Next renewal",
     "Next renewal" in one and "2020" not in one, one)
view = render_helpers._record_view(
    "subscriptions", {"renewal": "2020-06-01", "cadence": "yearly"})
gate("a named cadence is honoured (yearly keeps its month)",
     view.get("renewal", "").endswith("-06-01")
     and view["renewal"] >= base_date().isoformat(), view)
gate("a month-end renewal clamps to the short month",
     next_renewal("2026-01-31", None, datetime.date(2026, 2, 1))
     == "2026-02-28",
     next_renewal("2026-01-31", None, datetime.date(2026, 2, 1)))

# --- 6. money totals carry their currency, and the ledger owns spending --
ctl = store("money")
ctl.do_create("expenses", {"item": "coffee", "amount": 12.5,
                           "currency": "USD", "date": "2026-12-01"})
ctl.do_create("expenses", {"item": "coffee", "amount": 9.5,
                           "currency": "USD", "date": "2026-12-02"})
txt = render(ctl, "how much did i spend on coffee")
gate("a spend total names its currency and formats the amount",
     "The total is **USD 22.00** across 2 matching records" in txt, txt)
avg = render(ctl, "what is my average expense")
gate("an average names its currency too",
     "**Average: USD 11.00**" in avg, avg)
# the showcase script's documented baseline (10 USD rows, 412 total) must
# still average to the figure it prints there, 41.20
ctl = store("baseline")
for item, amount in (("coffee", 6), ("coffee", 16), ("coffee", 26),
                     ("coffee", 36), ("lunch", 25), ("lunch", 30),
                     ("taxi", 18), ("groceries", 120), ("internet", 45),
                     ("pharmacy", 90)):
    ctl.do_create("expenses", {"item": item, "amount": amount,
                               "currency": "USD"})
avg = render(ctl, "what is my average expense")
gate("the documented baseline averages 41.20 over 10 records",
     "**Average: USD 41.20**" in avg and "10 matching records" in avg
     and "total USD 412.00" in avg, avg)

# an uploaded data file must not take a spending question away from the
# ledger, while a question about the file itself still reaches it
ctl = store("precedence")
STAGE = os.path.join(DATA, "stage")
os.makedirs(STAGE, exist_ok=True)
p_xml = os.path.join(STAGE, "orders.xml")
with open(p_xml, "w") as fh:
    fh.write("""<?xml version="1.0"?><orders>
<order><order_id>SO-1</order_id><customer>Acme</customer><product>A</product><quantity>2</quantity><unit_price>10.00</unit_price><currency>USD</currency><ordered_at>2026-11-01</ordered_at></order>
<order><order_id>SO-2</order_id><customer>Beta</customer><product>B</product><quantity>1</quantity><unit_price>20.00</unit_price><currency>USD</currency><ordered_at>2026-11-02</ordered_at></order>
</orders>
""")
read = ctl.handle("Read that", files=[("orders.xml", p_xml)])
gate("the data file is filed", read.get("status") == "done",
     rebar_api.render(read)[:120])
ctl.handle("i spent 25 dollars on lunch on monday")
ctl.handle("i spent 30 dollars on coffee on tuesday")
txt = render(ctl, "how much did i spend in total")
gate("a spend total answers from the ledger, not the uploaded file",
     "The total is **USD 55.00** across 2 matching records" in txt
     and "Total order value" not in txt, txt)
txt = render(ctl, "Average sales?")
gate("a question about the file still answers from the file",
     "| Currency |" in txt and "USD" in txt, txt)

# --- 7. a compound request shows every part it did ------------------------
ctl = store("compound")
txt = render(ctl,
             "add honey to my shopping list and schedule a meeting with "
             "Mia on tuesday at 9am")
gate("both halves of a two-tool request are reported",
     "Honey" in txt and "Meeting with Mia" in txt, txt)
gate("both halves are stored",
     [r.get("item") for r in ctl._load("shopping")] == ["honey"]
     and len(ctl._load("meetings")) == 1,
     (ctl._load("shopping"), ctl._load("meetings")))
txt = render(ctl, "add oats and tea to my shopping list")
items = [r.get("item") for r in ctl._load("shopping")]
gate("two items in one request are both stored",
     items == ["honey", "oats", "tea"], items)
gate("the earlier item is not corrupted by the later writes",
     ctl._load("shopping")[0].get("item") == "honey", ctl._load("shopping"))

# --- 8. a comparison is laid out readably, with exact figures ------------
ctl = store("compare")
ctl.do_create("expenses", {"item": "coffee", "amount": 12,
                           "currency": "USD", "date": "2026-12-01"})
ctl.do_create("expenses", {"item": "coffee", "amount": 30,
                           "currency": "USD", "date": "2026-12-02"})
ctl.do_create("expenses", {"item": "lunch", "amount": 25,
                           "currency": "USD", "date": "2026-12-03"})
ctl.do_create("expenses", {"item": "lunch", "amount": 30,
                           "currency": "USD", "date": "2026-12-04"})
txt = render(ctl, "how much did i spend on coffee compared to lunch")
gate("the comparison leads with the two things in the asked order",
     txt.startswith("**coffee vs lunch**"), txt)
gate("each side keeps its own total, count and currency",
     "- coffee: USD 42.00 across 2 records" in txt
     and "- lunch: USD 55.00 across 2 records" in txt, txt)
gate("the difference is exact and carries the currency",
     "**Difference: USD 13.00**" in txt, txt)

print("SHOWCASE-RECORDS-%s" % ("OK" if FAILS == 0 else "FAILED"))
sys.exit(1 if FAILS else 0)
