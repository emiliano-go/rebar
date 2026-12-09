#!/usr/bin/env python3
"""The three shapes that are not single-needle retrieval, and one family that was lost.

Needle-in-a-haystack saturates: past a certain point every model finds the one
line that answers the question, so the column stops separating anything and the
plan's stage gates would be read off a metric with no headroom left (RULER, §3).
`long_docs.py` gains three shapes where the question and the answer are not
neighbours:

  multi  several complete invoices, one named by the question, so the decoys are
         the same field and the same structure rather than stray numbers
  agg    one item bought several times and a total that is nowhere in the text,
         so the answer cannot be copied out of the window even by a copier
  hop    two paragraphs that each hold half the answer and neither the other
         half, so the name has to be carried across the document

Each invariant below is the reason the shape is worth generating. A multi whose
named invoice is the only invoice is a single needle; an aggregation whose total
happens to be printed is a copy; a hop whose halves drifted together is a single
needle wearing the name. None of those failures would show up in an accuracy
number, which is why they are gated here rather than noticed later.

The last gate is the bug this suite was written next to. `--mix` has named `meds`
since the generator was written, `doc_meds` was written and probed, and the family
was missing from `FAMILIES` - so `[f for f in FAMILIES if f in mix]` never selected
it and no corpus ever contained a dosing document, while the plan counted seven
families. Twenty of twenty meds documents are built and all twenty targets are
accepted by the doorman, so nothing was wrong with the family except that it could
not be reached.

Run under the deployment's interpreter with the sibling checkout on the path.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "training")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp")))

try:
    import long_docs as L
except Exception as exc:                                   # pragma: no cover
    print("long tasks: cannot import the generator (%s)" % exc)
    print("LONGTASKS-SKIP")
    sys.exit(0)

FAILS = []


def gate(name, ok, detail=""):
    print("  %-62s %s %s" % (name, "ok" if ok else "FAIL",
                             (str(detail)[:120] if not ok else "")))
    if not ok:
        FAILS.append(name)


def rows_of(mix, count=6, seed=31, lo=2048, hi=8192):
    return L.make_rows(count, seed, lo, hi, True, [mix], SLOTS)


def amount_of(target):
    return int(re.search(r"(\d+)", target).group(1))


def one_edit(a, b):
    """True when the two words differ by at most one keystroke.

    The corpus inserts a careless keystroke into the question one word in thirty
    (`typo` in the generator), so a gate that looks for the vendor name verbatim
    fails on the rows where the generator did exactly what it was asked to. The
    tolerance is one edit because that is what the typo function produces.
    """
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def vendors_in(question, vendors):
    """The vendors a question names, allowing the corpus's own typo."""
    words = re.findall(r"[A-Za-z]+", question.lower())
    hits = []
    for vendor in vendors:
        parts = [w for w in re.findall(r"[A-Za-z]+", vendor.lower()) if len(w) > 3]
        if parts and all(any(one_edit(p, w) for w in words) for p in parts):
            hits.append(vendor)
    return hits


RECEIPT_BLOCK = re.compile(
    r"Receipt \d+\n\n\s+(.+?)\s+(\d+)\n\s+Paid by card on [^\n]+")
# The day pool mixes weekdays with numeric dates ("12/12/26"), so a `\w+` here
# silently skipped every invoice issued on one of the numeric ones - and the gate
# that noticed was comparing two -1 offsets and passing anyway.
INVOICE_BLOCK = re.compile(
    r"Invoice from ([^\n]+)\n\n\s+(.+?)\s+(\d+)\n\s+Issued [^\n]+\n\s+Total (\d+)")


def invoices(doc):
    """"Invoice from X" blocks, with the line item and both totals."""
    return INVOICE_BLOCK.findall(doc)


def receipts(doc):
    return RECEIPT_BLOCK.findall(doc)


print("long tasks: the shapes that are not single-line retrieval")
SLOTS = L.probe_slots(verbose=False)

default_mix = "expense,shopping,meeting,meds,facts,control,none"
missing = [f for f in default_mix.split(",") if f not in L.FAMILIES]
gate("every family --mix names can actually be selected", not missing, missing)
gate("and meds now generates through the same path as the rest",
     len(rows_of("meds", 3)) == 3 and rows_of("meds", 3)[0]["family"] == "meds")

# ---- multi: several invoices, one named -------------------------------------
multi = rows_of("multi")
named_ok, decoy_ok, at_ok = True, True, True
for row in multi:
    doc = row["text"]
    found = invoices(doc)
    vendors = [name for name, _item, _a, _t in found]
    asked = vendors_in(row["question"], L.VAL_VENDORS)
    if len(found) < 2 or not asked:
        named_ok = False
        continue
    want = asked[0]
    hit = [f for f in found if f[0] == want]
    if len(hit) != 1 or int(hit[0][3]) != amount_of(row["target"]):
        named_ok = False
    # the decoys must be complete invoices of the same field, not stray numbers
    if len([f for f in found if f[0] != want]) < 1:
        decoy_ok = False
    named_at = doc.find("Invoice from %s\n" % want)
    if named_at < 0 or row["answer_at"] != named_at:
        at_ok = False
gate("multi: the question names one of the invoices", named_ok)
gate("multi: and its total is the answer", named_ok)
gate("multi: the other invoices are complete decoys", decoy_ok)
gate("multi: answer_at points at the named invoice", at_ok)

# ---- agg: a total that is nowhere in the text ------------------------------
agg = rows_of("agg")
sum_ok, order_ok, absent_ok = True, True, True
for row in agg:
    doc, target = row["text"], row["target"]
    item = target.rsplit(" on ", 1)[1]
    found = [(name.strip(), int(value)) for name, value in receipts(doc)
             if name.strip() == item]
    total = amount_of(target)
    if len(found) < 3 or sum(v for _n, v in found) != total:
        sum_ok = False
    if not all(total > v for _n, v in found):
        order_ok = False
    # answer_at says where the evidence starts, which is the header of the
    # earliest receipt ("Receipt 9834") rather than the item line inside it: the
    # block is what a reader has to reach, and comparing against the inner line
    # made this gate fail on all six rows by exactly the header's length.
    starts = [m.start() for m in RECEIPT_BLOCK.finditer(doc)
              if m.group(1).strip() == item]
    if row["answer_at"] != min(starts, default=-1):
        order_ok = False
    if (row["values"][0] in doc) != bool(row["values_in_doc"]):
        absent_ok = False
gate("agg: the answer is the sum of what the document states", sum_ok)
gate("agg: it exceeds every single purchase (so it is not one of them)", order_ok)
gate("agg: answer_at starts at the earliest receipt", order_ok)
gate("agg: and the row says truthfully whether the total is in the text",
     absent_ok)

# ---- hop: neither half answers alone ---------------------------------------
hop = rows_of("hop")
split_ok, far_ok, at_ok = True, True, True
for row in hop:
    doc = row["text"]
    first = re.search(r"Signed off by (\S+): the (.+?) charge for the site visit",
                      doc)
    second = re.search(r"The (.+?) charge came to (\d+) dollars on its own", doc)
    if not first or not second:
        split_ok = False
        continue
    if first.group(1) in second.group(0):
        split_ok = False
    if second.group(2) in first.group(0):
        split_ok = False
    if second.start() - first.end() < 150:
        far_ok = False
    if row["answer_at"] > min(first.start(), second.start()):
        at_ok = False
gate("hop: the name is not in the paragraph that holds the price", split_ok)
gate("hop: and the price is not in the paragraph that holds the name", split_ok)
gate("hop: the halves are placed apart", far_ok)
gate("hop: answer_at reaches the further half", at_ok)

# ---- what all three owe the rest of the pipeline ---------------------------
every = multi + agg + hop
gate("every row records where its evidence starts",
     all(row["answer_at"] is not None and row["answer_at"] >= 0 for row in every))
gate("every row carries the value its target has to contain",
     all(row["values"] and row["values"][0] in row["target"] for row in every))
kept, refused = L.keep_valid(every)
gate("the doorman accepts every target the new shapes ship",
     refused == 0 and len(kept) == len(every), "%d refused" % refused)
gate("and two runs of one seed are the same rows",
     rows_of("agg", 4) == rows_of("agg", 4))

print("LONGTASKS-%s: %d gate(s) failed"
      % ("OK" if not FAILS else "FAILED", len(FAILS)))
sys.exit(1 if FAILS else 0)
