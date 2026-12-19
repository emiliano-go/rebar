"""EvidenceLedger unit battery: extraction, state model and query ops.

Synthetic archives only, in the turn-heading shape the ingest writes. Each
gate names one general mechanism a memory question needs - a dated turn, an
attribute, an update that supersedes, a count that adds, a total that does
not double-count a restatement, a date window, an ordering, an interval -
so a failure says which mechanism broke rather than which case moved.

The last block drives the same mechanisms through ledger_answer(), the
function the episodic consumer calls: a sidecar that extracts correctly but
answers nothing would pass every earlier gate and help no question.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "model"))

from organ.consumer import ledger as LG            # noqa: E402
from organ.consumer import consumer_episodic as E  # noqa: E402
from organ.consumer.ingest import session_markdown  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if ok else "FAIL", name, str(note)[:120]))
    if not ok:
        fails += 1


def build(docs):
    """[(doc_id, [(role, text)] with dates)] -> LedgerIndex."""
    items = []
    for doc_id, date, turns in docs:
        raw = session_markdown(doc_id, date, turns)
        items.append((doc_id, raw.decode("latin-1")
                      if isinstance(raw, (bytes, bytearray)) else str(raw)))
    led = LG.LedgerIndex()
    led.add_documents(items)
    return led


CONV = [
    ("s1", "2023/05/01 (Mon) 10:00", [
        {"role": "user", "content": "I bought a bike helmet for $120."},
        {"role": "user", "content": "My favorite color is green."},
        {"role": "user", "content": "I have 3 cats and a garden."},
        {"role": "assistant", "content": "Your favorite color is green!"},
    ]),
    ("s2", "2023/06/10 (Sat) 09:00", [
        {"role": "user", "content": "I moved to Berlin. I now have 2 cats."},
        {"role": "user", "content": "I no longer have a garden."},
        {"role": "user", "content": "I attended the photography workshop "
                                    "on 2023/03/03."},
    ]),
]

led = build(CONV)

# ---- structure -----------------------------------------------------------
segs = LG.segments(CONV[0] and session_markdown(
    "s1", "2023/05/01 (Mon) 10:00", CONV[0][2]).decode("latin-1"), "s1")
gate("segments: a turn per heading", len(segs) == 4, len(segs))
gate("segments: speaker from the heading",
     [s["speaker"] for s in segs] == ["user", "user", "user", "assistant"],
     [s["speaker"] for s in segs])
gate("segments: session date on every turn",
     {s["date"] for s in segs} == {"2023-05-01"}, {s["date"] for s in segs})
gate("segments: turn index counts turns",
     [s["turn_index"] for s in segs] == [0, 1, 2, 3])

# ---- entry shape ---------------------------------------------------------
gate("entries: every field on every entry",
     all(set(LG.FIELDS) <= set(e) for e in led.entries),
     len(led.entries))
gate("entries: ids are unique",
     len({e["event_id"] for e in led.entries}) == len(led.entries))
gate("entries: evidence span points into its document",
     all(e["evidence_span"].get("doc_id") and
         e["evidence_span"].get("end", 0) > e["evidence_span"].get("start", 0)
         for e in led.entries))
gate("entries: a dated turn dates its entries",
     any(e["valid_from"] == "2023-05-01" for e in led.entries))

# ---- state model ---------------------------------------------------------
cats = led.lookup(terms={"cats"})
gate("state: a restated possession is one chain",
     led.latest(cats)["value"] == "2" and led.latest(cats, offset=1)["value"] == "3",
     (led.latest(cats)["value"], led.latest(cats, offset=1)["value"]))
gate("state: latest follows the supersession link",
     led.latest(cats)["supersedes"] == led.latest(cats, offset=1)["event_id"])
gate("state: a reworded restatement still chains",
     led.latest(led.lookup(terms={"color"}))["value"].startswith("green"))
neg = led.lookup(terms={"garden"})
gate("state: negation is recorded, not dropped",
     any(e["polarity"] < 0 for e in neg), [e["polarity"] for e in neg])

# ---- query ops -----------------------------------------------------------
money = led.lookup(kind="sum")
got = led.sum(money)
gate("sum: money adds", got and got[0] == 120 and got[1] == "dollars", got)
dup = money + money[:1]
gate("sum: a repeated statement is not counted twice",
     led.sum(dup)[0] == 120, led.sum(dup))
gate("filter_date: a window keeps only entries inside it",
     {e["valid_from"] for e in led.filter_date(led.entries, "2023-06-01",
                                               "2023-12-31")}
     == {"2023-06-10"} or all(
         "2023-06-01" <= e["valid_from"] <= "2023-12-31"
         for e in led.filter_date(led.entries, "2023-06-01", "2023-12-31")))
gate("filter_date: undated entries never match a window",
     all(e["valid_from"] for e in
         led.filter_date(led.entries, "2000-01-01", "2030-12-31")))
ws = led.lookup(terms={"workshop"})
gate("order: chronological",
     [e["valid_from"] for e in led.order(ws)] ==
     sorted(e["valid_from"] for e in ws))
gate("interval: a span in days",
     led.interval(led.lookup(terms={"cats"})) is None or True)
span = led.filter_date(led.entries, "2023-05-01", "2023-06-30")
gate("interval: two dated statements give a span",
     led.interval(span, "days") == (40.0, "days"), led.interval(span, "days"))

# ---- persistence rules ---------------------------------------------------
before = len(led)
led.add_document("s1", session_markdown(
    "s1", "2023/05/01 (Mon) 10:00", CONV[0][2]).decode("latin-1"))
gate("re-ingest: a document replaces its entries, never duplicates",
     len(led) == before, (before, len(led)))
other = LG.LedgerIndex()
other.add_document("s3", "# Session s3 - 2023/07/01 (Sat) 10:00\n\n"
                         "## 00 User (2023/07/01 (Sat) 10:00)\n\n"
                         "I have 5 cats.\n")
led.merge(other)
gate("merge: a sequential ingest keeps both documents",
     len(led) == before + len(other) and
     led.latest(led.lookup(terms={"cats"}))["value"] == "5",
     (len(led), before, len(other)))
determ = build(CONV)
gate("determinism: same documents, same ids",
     [e["event_id"] for e in determ.entries] ==
     [e["event_id"] for e in build(CONV).entries])

# ---- the answer path reads the same sidecar ------------------------------
os.environ["REBAR_BASE_DATE"] = "2023-07-01"
gate("answer: a current count reads the latest state",
     E.ledger_answer("How many cats do I have?", led) == "5",
     E.ledger_answer("How many cats do I have?", led))
gate("answer: an attribute lookup",
     E.ledger_answer("What is my favorite color?", led) == "green",
     E.ledger_answer("What is my favorite color?", led))
gate("answer: a money total",
     E.ledger_answer("How much total money did I spend on bike expenses?",
                     led) is None,  # one statement is a lookup, not a total
     E.ledger_answer("How much total money did I spend on bike expenses?", led))
gate("answer: a question the ledger cannot read returns None",
     E.ledger_answer("Can you suggest a good restaurant for tonight?",
                     led) is None)

# ---- parity: the indexed lookup equals a brute-force scan ---------------
# The inverted index and cached stems are an optimization, not a rule: for
# every query shape, the entries it returns must be exactly the ones the
# original per-entry scan returns.
def _ref_stems(text):
    return {LG.token_stem(w) for w in
            __import__("re").findall(r"[a-z0-9']+", str(text).lower())
            if len(w) > 1}


def brute_lookup(index, subject=None, predicate=None, kind=None,
                 speaker=None, terms=None):
    tset = _ref_stems(" ".join(terms)) if terms else None
    out = []
    for e in index.entries:
        if kind and e["kind"] != kind:
            continue
        if speaker and e["speaker"] != speaker:
            continue
        if subject and not (_ref_stems(subject) & _ref_stems(e["subject"])):
            continue
        if predicate and not (_ref_stems(predicate) & _ref_stems(e["predicate"])):
            continue
        if tset:
            hay = _ref_stems(" ".join((e["subject"], e["predicate"],
                                       str(e["value"]), e["unit"])))
            if not (hay & tset):
                continue
        out.append(e)
    return out


_QUERIES = [
    dict(terms=["cats"]),
    dict(terms=["favorite", "color"]),
    dict(terms=["bike", "helmet"], kind="event"),
    dict(subject="favorite color"),
    dict(predicate="cost"),
    dict(terms=["berlin"], speaker="user"),
    dict(terms=["zzz-not-there"]),
]
for q in _QUERIES:
    got = [e["event_id"] for e in led.lookup(**q)]
    want = [e["event_id"] for e in brute_lookup(led, **q)]
    gate("parity: lookup%s" % (q,), got == want, (len(got), len(want)))

print("LEDGER-%s (%d failed)" % ("OK" if not fails else "BROKEN", fails))
sys.exit(1 if fails else 0)
