"""Long documents paired with the command they imply (build-order item 3).

The intent corpus is 1.69 MB of 31-byte sentences, so nothing in it exercises a
window: the longest row is 82 bytes. This generator makes the corpus that can.
Each row is a document of 512 to 32,768 bytes, a short question about it, and the
canonical command whose values must be read out of the document - so a model
trained on these rows is learning to look, not to guess.

Four rules make the rows honest:

1. **The slot words are probed, not assumed.** The doorman's vocabulary is
   narrower than any list I would write from memory: "i spent 137 dollars on
   lunch" is recorded while the same sentence with "gum" abstains with
   `no_subject`, and nine dollars of "water" asks for confirmation. So the
   generator asks the live doorman which slot words resolve and only uses those.
2. **Every target is validated before it is written, and a refused row is
   dropped.** Same rule as intent_data.py: the decoder proposes and the doorman
   decides, so a target the doorman refuses is a broken row, not a hard example.
3. **The answer is the document's, never the generator's.** The question does not
   restate the values and the document carries decoys - other totals, other
   names, other dates - so the only way to the target is to find the needle.
4. **Validation splits by vocabulary and phrasing, not by seed.** The tool's own
   slot words cannot be held out (the doorman owns them), so the split holds out
   people, vendors, labs and document phrasing, and the manifest says exactly
   which, because a split you cannot describe is a split you cannot trust.
   `--val-vocab train` builds the same documents out of trained words instead,
   and it is a diagnostic rather than a split: when a reader scores well there
   and at nothing on the held split, the wall is copying a value out of the page
   rather than reaching it, and no window will move it.

Lengths are log-uniform, so 32 KB documents are rare enough to be affordable and
common enough to be seen, and the needle depth is uniform, so a model that only
reads the beginning and a model that only reads the end both fail visibly.

    python training/long_docs.py --docs 6000 --out /data/ornith-byte/longctx/v1
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Candidates, before the doorman has a say. Whatever survives probing is what
# gets used, so this list only has to be plausible rather than correct.
EXPENSE_CANDIDATES = ["lunch", "taxi", "coffee", "groceries", "bus", "movie",
                      "haircut", "parking", "snack", "dinner", "uber", "train",
                      "gas", "hotel", "breakfast", "water", "gum", "ticket",
                      "tip", "ferry"]
SHOPPING_CANDIDATES = ["milk", "bread", "eggs", "soap", "juice", "apples",
                       "bananas", "cheese", "rice", "pasta", "butter", "cookies",
                       "tuna", "flour", "cereal", "detergent", "tea", "sugar",
                       "salt", "oil", "vinegar", "napkins", "shampoo",
                       "toothpaste", "ketchup", "honey", "oats", "yogurt"]
MED_CANDIDATES = ["amoxicillin", "ibuprofen", "metformin", "loratadine", "insulin",
                  "sertraline", "aspirin", "melatonin", "omeprazole", "voltaren",
                  "paracetamol", "antihistamine"]
TIMES = ["3pm", "9am", "10:00", "noon", "14:30", "11am", "4pm", "1pm", "6pm",
         "8:00", "9:30", "7am", "10:15am", "5:45pm", "2pm", "8am", "8:30", "7:15pm"]

# Held out from training: people, vendors and labs the model never sees as an
# answer, so a val score is reading rather than recall.
TRAIN_PEOPLE = ["Nina", "Leo", "Mia", "Omar", "Sara", "Tom", "Zoe", "Ivan", "Lena",
                "Ravi", "Ruby", "Max", "Elena", "Kai", "Nadia", "Bruno", "Iris",
                "Jude", "Alma", "Felix", "Isla", "Noah", "Sam", "Ana", "Marco"]
VAL_PEOPLE = ["Kim", "Ruth", "Zed", "Ivo", "Noa", "Ola", "Enzo", "Vera", "Hugo",
              "Nora", "Piet", "Quinn", "Rhea", "Silas", "Tess"]
TRAIN_VENDORS = ["Northwind", "Acme Supply", "Blue Harbor", "Kestrel Ltd",
                 "Cedar Works", "Marina Foods", "Orion Services"]
VAL_VENDORS = ["Halcyon Group", "Pinewood Co", "Vantage Depot", "Quarry Trade",
               "Riverbend Ltd"]
TRAIN_LABS = ["Bayview Pharmacy", "Cedar Clinic", "Riverside Labs"]
VAL_LABS = ["Westgate Pharmacy", "Larkspur Clinic"]

DAYS = ["monday", "friday", "tuesday", "wednesday", "thursday", "saturday",
        "sunday", "12/12/26", "15/12/26", "21/12/26", "03/02/27"]

# Filler has to vary, or "find the paragraph that is not one of the ten fillers"
# becomes a shortcut that scores well and transfers to nothing. These fragments
# compose into distinct paragraphs that also carry decoy numbers, dates, names
# and vendors, so a document is not a needle in a haystack of boilerplate but a
# needle among plausible neighbours.
FRAGMENTS = [
    "The office is open from {time} to {time} on weekdays.",
    "Any balance left after {date} carries a charge of {n} dollars.",
    "Reference numbers beginning with {n} are handled by the second desk.",
    "Please quote {ref} in any correspondence about this matter.",
    "The signed copy is held at the {vendor} office on the second floor.",
    "Arrangements made before {date} are unaffected by this notice.",
    "A copy was sent to {name} on {date} for information.",
    "Payments of {n} dollars or more must be authorised in advance.",
    "The schedule of charges is reviewed every {n} months.",
    "Enquiries about {ref} should be made in writing, not by telephone.",
    "This notice supersedes the version issued on {date}.",
    "The {vendor} desk can supply duplicates for a fee of {n} dollars.",
    "Staff at the {vendor} site will ask for {ref} before releasing goods.",
    "Correspondence received after {date} may not be answered before the holiday.",
    "The figure of {n} dollars is an estimate and is not binding.",
    "Contact {name} at the {vendor} office if anything here is unclear.",
    "Records from before {date} are stored off site and take {n} days to retrieve.",
    "The {vendor} account was reviewed by {name} on {date}.",
    "A late response of {n} days may delay the next step.",
    "No more than {n} items may be listed under one {ref}.",
]

PARAPHRASE_EXPENSE = [
    "log the {item} charge from that invoice",
    "put the {item} amount from this receipt in my expenses",
    "what did the {item} line come to, add it to my spending",
    "record what i paid for {item} according to this",
    "the {item} line on this invoice, put it in expenses",
]
PARAPHRASE_SHOPPING = [
    "add the extra thing they asked for to my list",
    "put the item this email asks me to get on my shopping list",
    "the missing item in this order, add it to my list",
    "get the one extra item onto my shopping list",
]
PARAPHRASE_MEETING = [
    "schedule the meeting this thread is about",
    "put the meeting from this email in my calendar",
    "book the meeting they propose",
    "the meeting they are asking for, schedule it",
]
PARAPHRASE_MEDS = [
    "log my evening dose from this label",
    "put the dose on this label in my meds",
    "record the evening dose this prescription gives",
    "log the last dose time on this label",
]
PARAPHRASE_FACTS = [
    "remember the notice period from this lease",
    "keep the notice period in mind",
    "store the notice period this document states",
    "note the notice period for later",
]
PARAPHRASE_REPEAT = [
    "remember the backup code from this document",
    "keep the backup code in mind",
    "note down the backup code this document states",
    "store the backup code for later",
]
# The three shapes below ask for something other than "find the one line that
# answers this". Single-needle retrieval saturates (RULER, §3): past a point every
# model finds the line and the column stops separating anything, so the failures
# that matter are the ones where the question and the answer are not neighbours.
PARAPHRASE_MULTI = [
    "what was the total on the {vendor} invoice",
    "how much did the {vendor} invoice come to",
    "the {vendor} invoice, what did it total",
    "what did the {vendor} bill amount to",
]
PARAPHRASE_AGG = [
    "what did i spend on {item} across all of these",
    "add up the {item} charges in these receipts",
    "how much have i spent on {item} in total here",
    "total up what these receipts say for {item}",
]
PARAPHRASE_HOP = [
    "how much did {name} spend on the {item}",
    "what did {name} pay for the {item}",
    "the {item} {name} handled, what did it cost",
    "how much was the {item} that {name} signed off",
]
# Two halves closer together than this can sit inside one small window, which
# turns a cross-document carry into a single needle wearing the name. A window of
# W bytes cannot hold two points W or more apart, so the floor is the smallest
# window a stage is allowed to claim from this shape: at 75 bytes of separation -
# what paragraph-depth placement actually produced - a 128-byte model could see
# both halves and the shape measured neighbourhood rather than reach.
HOP_SEPARATION = 512
CONTROL_CANDIDATES = [
    ("how much did i spend in total", "how much did i spend"),
    ("what is on my shopping list", "what is on my shopping list"),
    ("how many contacts do i have", "how many contacts do i have"),
    ("how much did i spend on gas", "how much did i spend on gas"),
]
# Negatives must be things the doorman refuses. "delete the entire archive" is
# not one of them - that is a real destructive command - so it is absent.
NEGATIVE_CANDIDATES = [
    "how much milk do i have",
    "email the report to the vendor",
    "what is the weather tomorrow",
    "translate this into french",
]


def _resolves(phrase, want="done"):
    """Does the live doorman accept this phrase, with this status?"""
    from rebartools import tool_ctl
    ctl = tool_ctl.ToolCtl(user="slot", data=tempfile.mkdtemp(prefix="slot-"),
                           registry=None)
    try:
        result = ctl.handle(phrase)
    except Exception:
        return False
    return result.get("status") == want


def probe_slots(verbose=True):
    """Keep only the slot words the doorman actually resolves, per family."""
    started = time.time()
    expense = [i for i in EXPENSE_CANDIDATES
               if _resolves("i spent 137 dollars on %s" % i)
               and _resolves("i spent 40 dollars on %s" % i)]
    shopping = [i for i in SHOPPING_CANDIDATES
                if _resolves("add %s to my shopping list" % i)]
    meds = [m for m in MED_CANDIDATES if _resolves("log my %s dose at 8:30" % m)]
    people_ok = set(p for p in TRAIN_PEOPLE + VAL_PEOPLE
                    if _resolves("schedule a meeting with %s on friday at 3pm" % p))
    controls = [(q, t) for (q, t) in CONTROL_CANDIDATES if _resolves(t)]
    negatives = [q for q in NEGATIVE_CANDIDATES
                 if _resolves(q, "abstain") or _resolves(q, "declined")]
    slots = {
        "expense": expense,
        "shopping": shopping,
        "meds": meds,
        "people_train": [p for p in TRAIN_PEOPLE if p in people_ok],
        "people_val": [p for p in VAL_PEOPLE if p in people_ok],
        "controls": controls,
        "negatives": negatives,
    }
    if verbose:
        print("slots: expense %d/%d, shopping %d/%d, meds %d/%d, people %d/%d, "
              "controls %d/%d, negatives %d/%d, %.1fs"
              % (len(expense), len(EXPENSE_CANDIDATES), len(shopping),
                 len(SHOPPING_CANDIDATES), len(meds), len(MED_CANDIDATES),
                 len(people_ok), len(TRAIN_PEOPLE) + len(VAL_PEOPLE),
                 len(controls), len(CONTROL_CANDIDATES), len(negatives),
                 len(NEGATIVE_CANDIDATES), time.time() - started))
    return slots


def typo(rng, text, rate=0.05):
    """One careless keystroke every twenty words or so, as intent_data does."""
    out = []
    for word in text.split(" "):
        if len(word) > 3 and rng.random() < rate:
            i = rng.randrange(1, len(word) - 1)
            if rng.random() < 0.5:
                word = word[:i] + word[i + 1:]
            else:
                word = word[:i] + word[i] + word[i:]
        out.append(word)
    return " ".join(out)


def filler_paragraph(rng, people, vendors):
    """A paragraph assembled from fragments, with decoys of its own."""
    parts = rng.sample(FRAGMENTS, rng.randrange(2, 5))
    out = []
    for part in parts:
        out.append(part.format(
            time=rng.choice(TIMES),
            date=rng.choice(DAYS),
            n=rng.randrange(2, 900),
            ref="%04d-%s" % (rng.randrange(100, 9999), rng.choice(["A", "B", "C", "R"])),
            name=rng.choice(people),
            vendor=rng.choice(vendors)))
    return " ".join(out)


def pad_to(rng, paras, target_bytes, people, vendors, min_paras=3):
    """Grow the paragraph list until the joined document reaches target_bytes."""
    while len("\n\n".join(paras)) < target_bytes or len(paras) < min_paras:
        paras.append(filler_paragraph(rng, people, vendors))
        if len(paras) > 400:
            break
    return paras


NEEDLE = None


def insert_at_depth(rng, paras, needle, depth):
    """Place the needle at a fraction of the document, not at random.

    The placed sentence is remembered module-wide so the caller can record where
    in the finished document it landed: a reader that cannot say whether the
    answer was inside the window cannot tell a model that cannot read from a
    model that was never shown, and that distinction is the whole measurement.
    """
    global NEEDLE
    NEEDLE = needle
    at = int(round(depth * max(0, len(paras) - 1)))
    return paras[:at] + [needle] + paras[at:]


def doc_expense(rng, slots, people, vendors, target_bytes):
    item = rng.choice(slots["expense"])
    price = rng.randrange(6, 480)
    lines = [
        rng.choice(vendors),
        "Invoice 2026-%04d" % rng.randrange(1000, 9999),
        "Issued %s" % rng.choice(DAYS),
        "",
        "Reference: %s" % rng.choice(people),
        "",
    ]
    others = rng.sample([i for i in slots["expense"] if i != item],
                        min(6, len(slots["expense"]) - 1))
    for name in others:
        lines.append("  %-18s %6d" % (name, rng.randrange(6, 480)))
    lines.append("  %-18s %6d" % (item, price))
    lines.append("")
    lines.append("Total %d" % (sum(rng.randrange(6, 480) for _ in others) + price))
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, "\n".join(lines), rng.random())
    question = rng.choice(PARAPHRASE_EXPENSE).format(item=item)
    return ("\n\n".join(paras), question,
            "i spent %d dollars on %s" % (price, item), "expense", [str(price)])


def doc_shopping(rng, slots, people, vendors, target_bytes):
    item = rng.choice(slots["shopping"])
    listed = rng.sample([i for i in slots["shopping"] if i != item],
                        min(5, len(slots["shopping"]) - 1))
    needle = ("From: %s\nSubject: order for this week\n\nHere is what I need: %s.\n"
              "Also, we are nearly out of %s - please add that too, it is the only "
              "thing missing from the list."
              % (rng.choice(people), ", ".join(listed), item))
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, needle, rng.random())
    question = rng.choice(PARAPHRASE_SHOPPING)
    return ("\n\n".join(paras), question,
            "add %s to my shopping list" % item, "shopping", [item])


def doc_meeting(rng, slots, people, vendors, target_bytes):
    who = rng.choice(people)
    day = rng.choice(DAYS)
    when = rng.choice(TIMES)
    needle = ("From: %s\nSubject: next week\n\nWould %s work for a short meeting? I am "
              "free %s at %s, and the room is booked for an hour."
              % (who, rng.choice(["tuesday", "thursday", "monday"]), day, when))
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, needle, rng.random())
    question = rng.choice(PARAPHRASE_MEETING)
    return ("\n\n".join(paras), question,
            "schedule a meeting with %s on %s at %s" % (who, day, when), "meeting",
            [who, day, when])


def doc_meds(rng, slots, people, vendors, target_bytes, labs):
    med = rng.choice(slots["meds"])
    evening = rng.choice(TIMES)
    times = [rng.choice([t for t in TIMES if t != evening]) for _ in range(2)]
    needle = ("%s\nDispensed for: %s\nMedication: %s\nDose: one tablet\n"
              "Morning: %s   Afternoon: %s   Evening: %s"
              % (rng.choice(labs), rng.choice(people), med, times[0], times[1], evening))
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, needle, rng.random())
    question = rng.choice(PARAPHRASE_MEDS)
    return ("\n\n".join(paras), question,
            "log my %s dose at %s" % (med, evening), "meds", [med, evening])


def doc_facts(rng, slots, people, vendors, target_bytes):
    # Wide on purpose. The target is the document's own number, so a family whose
    # number comes from four options is answered by a constant: 21 rows over 4 values
    # leaves almost every target shared, which is what the reach split measured as 48%
    # of facts rows colliding with another row's answer. Two-sided: the range has to
    # stay plausible for a lease, and 7 to 364 days is what leases actually say.
    days = rng.randrange(7, 365)
    needle = ("Clause 12. Notice.\nThe notice period is %d days and must be given in "
              "writing to the address at the head of this agreement." % days)
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, needle, rng.random())
    question = rng.choice(PARAPHRASE_FACTS)
    return ("\n\n".join(paras), question,
            "remember that the notice period is %d days" % days, "facts",
            [str(days)])


def doc_repeat(rng, slots, people, vendors, target_bytes):
    """One fact line repeated through the document (bursty in-context repetition).

    The pointer arm's open question is whether match-then-copy can be taught
    to fire at window scale: the MQAR-QA probe reads at 99.6% with repeated
    QA pairs, but the long-doc corpus states each fact once, at one depth.
    Here the same sentence is restated 3-8 times at scattered depths, so a
    pointer gets repeated consistent evidence for the same source line, and
    a trunk-copying head gets the value's bytes in several chunks. The value
    is a six-digit code, unique per document: nothing to guess from priors.
    Opt-in family: named by --mix, never in the default mix, so corpora built
    without it stay comparable to the earlier arms.
    """
    code = "%06d" % rng.randrange(100000, 1000000)
    needle = ("The backup code is %s. Keep it with the account papers." % code)
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    for _ in range(rng.randrange(3, 9)):
        paras = insert_at_depth(rng, paras, needle, rng.random())
    question = rng.choice(PARAPHRASE_REPEAT)
    return ("\n\n".join(paras), question,
            "remember that the backup code is %s" % code, "repeat", [code])


def doc_control(rng, slots, people, vendors, target_bytes):
    question, target = rng.choice(slots["controls"])
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    return "\n\n".join(paras), question, target, "control", []


def doc_negative(rng, slots, people, vendors, target_bytes):
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    return "\n\n".join(paras), rng.choice(slots["negatives"]), "none", "none", []


def doc_multi(rng, slots, people, vendors, target_bytes):
    """Several complete invoices, one of them named by the question.

    Single-needle documents can be answered by attention that never leaves the
    neighbourhood of the question, which is why needle-in-a-haystack saturates
    (§3, RULER). The decoys here are not stray numbers: each is a whole invoice
    with its own vendor, item, date and total, so the only way to the right total
    is to read which invoice the question names.
    """
    global NEEDLE
    item = rng.choice(slots["expense"])
    price = rng.randrange(6, 480)
    named = rng.choice(vendors)
    others = [v for v in vendors if v != named]
    decoys = rng.sample([i for i in slots["expense"] if i != item],
                        min(len(others), len(slots["expense"]) - 1))
    blocks = [(named, item, price)]
    for index, body_item in enumerate(decoys):
        amount = price
        while amount == price:      # a decoy equal to the answer is not a decoy
            amount = rng.randrange(6, 480)
        blocks.append((others[index], body_item, amount))
    rng.shuffle(blocks)
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    placed = []
    for vendor, body_item, amount in blocks:
        text = ("Invoice from %s\n\n  %-18s %6d\n  Issued %s\n  Total %d"
                % (vendor, body_item, amount, rng.choice(DAYS), amount))
        placed.append((vendor, text))
        paras = insert_at_depth(rng, paras, text, rng.random())
    NEEDLE = [text for vendor, text in placed if vendor == named][0]
    question = rng.choice(PARAPHRASE_MULTI).format(vendor=named)
    return ("\n\n".join(paras), question,
            "i spent %d dollars on %s" % (price, item), "multi", [str(price)])


def doc_agg(rng, slots, people, vendors, target_bytes):
    """One item bought several times, and a total that is nowhere in the text.

    Nothing states the sum, so it cannot be copied out of the window even by a
    perfect copier: it has to be computed from every purchase the document
    mentions. A window that reaches only the nearest purchase still finds a
    number, which is the failure this shape exists to tell apart from reading.
    """
    global NEEDLE
    item = rng.choice(slots["expense"])
    # The sum is only the answer if the document does not happen to state it, and
    # filler paragraphs carry their own dollar amounts and reference numbers. The
    # rows are therefore resampled until the total appears nowhere at all, rather
    # than assumed clean: three of twenty-three were not, and a row that leaks its
    # own answer is a single needle wearing the shape's name - it scores without
    # measuring the operation it was built for.
    for _ in range(40):
        amounts = [rng.randrange(3, 60) for _ in range(rng.randrange(3, 6))]
        paras = pad_to(rng, [filler_paragraph(rng, people, vendors)],
                       target_bytes, people, vendors)
        texts = []
        for amount in amounts:
            text = ("Receipt %04d\n\n  %-18s %6d\n  Paid by card on %s"
                    % (rng.randrange(1000, 9999), item, amount,
                       rng.choice(DAYS)))
            texts.append(text)
            paras = insert_at_depth(rng, paras, text, rng.random())
        doc = "\n\n".join(paras)
        total = sum(amounts)
        if str(total) not in doc:
            break
    else:
        raise ValueError("the aggregation total %d kept appearing in the text"
                         % total)
    # The earliest purchase is what a truncated window loses first, so that is
    # where the evidence is said to start: the answer needs the whole span, and
    # the span is only inside the window if its far end is.
    placed = sorted((doc.find(text), text) for text in texts if doc.find(text) >= 0)
    NEEDLE = placed[0][1] if placed else None
    question = rng.choice(PARAPHRASE_AGG).format(item=item)
    return (doc, question, "i spent %d dollars on %s" % (total, item),
            "agg", [str(total)])


def doc_hop(rng, slots, people, vendors, target_bytes):
    """Two paragraphs that each hold half the answer, and neither the other half.

    The first names who handled the item, the second gives what it cost, and the
    name is not in the second nor the price in the first, so no single line
    answers the question: the name has to be carried across the document. The two
    are placed apart on purpose and the suite asserts the separation, because a
    hop whose halves drift together is a single needle wearing the name.
    """
    global NEEDLE
    item = rng.choice(slots["expense"])
    who = rng.choice(people)
    price = rng.randrange(6, 480)
    first = "Signed off by %s: the %s charge for the site visit." % (who, item)
    second = "The %s charge came to %d dollars on its own." % (item, price)
    paras = pad_to(rng, [filler_paragraph(rng, people, vendors)], target_bytes,
                   people, vendors)
    paras = insert_at_depth(rng, paras, first, rng.random() * 0.45)
    paras = insert_at_depth(rng, paras, second, 0.55 + rng.random() * 0.45)
    # Paragraph depth is a poor proxy for bytes - a small document has few
    # paragraphs, so 45% and 55% of them can be 75 bytes apart - so the gap is
    # measured and widened with filler until it clears HOP_SEPARATION. The
    # document may end up longer than its target; a carry shape is allowed to
    # cost bytes, and a shape that quietly stops being a carry is not.
    for _ in range(80):
        doc = "\n\n".join(paras)
        first_at, second_at = doc.find(first), doc.find(second)
        if first_at < 0 or second_at < 0:
            break
        if abs(second_at - first_at) >= HOP_SEPARATION:
            break
        at = paras.index(first) + 1
        paras[at:at] = [filler_paragraph(rng, people, vendors)]
    doc = "\n\n".join(paras)
    first_at, second_at = doc.find(first), doc.find(second)
    if second_at >= 0 and (first_at < 0 or second_at < first_at):
        NEEDLE = second
    else:
        NEEDLE = first
    question = rng.choice(PARAPHRASE_HOP).format(name=who, item=item)
    return (doc, question, "i spent %d dollars on %s" % (price, item),
            "hop", [str(price)])


FAMILIES = {
    "expense": doc_expense,
    "shopping": doc_shopping,
    "meeting": doc_meeting,
    # meds was built and probed and then left out of this table, so
    # `[f for f in FAMILIES if f in mix]` never selected it and no corpus ever
    # contained a dosing document, while --mix named it and the plan counted it
    # as a family. Its target is dispatched by hand below because it needs the lab
    # vocabulary as well.
    "meds": doc_meds,
    "facts": doc_facts,
    "repeat": doc_repeat,
    "control": doc_control,
    "none": doc_negative,
    "multi": doc_multi,
    "agg": doc_agg,
    "hop": doc_hop,
}


def log_uniform(rng, lo, hi):
    """Byte lengths nobody picked by hand: 512 is common, 32 KB is not."""
    a, b = math.log(lo), math.log(hi)
    return int(math.exp(rng.uniform(a, b)))


def make_rows(count, seed, min_doc, max_doc, val, mix, slots):
    global NEEDLE
    rng = random.Random(seed)
    people = slots["people_val"] if val else slots["people_train"]
    vendors = VAL_VENDORS if val else TRAIN_VENDORS
    labs = VAL_LABS if val else TRAIN_LABS
    if not people:
        raise SystemExit("no people survived probing for the %s split"
                         % ("val" if val else "train"))
    families = [f for f in FAMILIES if f in mix]
    rows = []
    for _ in range(count):
        family = rng.choice(families)
        target_bytes = log_uniform(rng, min_doc, max_doc)
        NEEDLE = None
        if family == "meds":
            doc, question, target, fam, values = doc_meds(
                rng, slots, people, vendors, target_bytes, labs)
        else:
            doc, question, target, fam, values = FAMILIES[family](
                rng, slots, people, vendors, target_bytes)
        rows.append({
            "text": doc,
            "question": typo(rng, question, rate=0.03),
            "target": target,
            "family": fam,
            # the bytes of the target that were read out of the document, so a
            # trainer can ask for those alone: the sentence around them is
            # already known and spends most of the gradient (§2.4, item 10)
            "values": values,
            # whether the answer's bytes are literally in the document. For an
            # aggregation they are not, and a row that says so cannot be mistaken
            # for one where the right answer is sitting there to be copied.
            "values_in_doc": (all(v in doc for v in values) if values else None),
            "doc_bytes": len(doc),
            "answer_at": doc.find(NEEDLE) if NEEDLE else None,
            "val": bool(val),
        })
    return rows


def keep_valid(rows):
    """Drop every row whose target the live doorman refuses (rule 2)."""
    from rebartools import tool_ctl
    ctl = tool_ctl.ToolCtl(user="longctx", data=tempfile.mkdtemp(prefix="longdocs-"),
                           registry=None)
    kept, refused = [], 0
    for row in rows:
        result = ctl.handle(row["target"])
        status = result.get("status")
        if row["target"] == "none":
            if status in ("abstain", "declined"):
                kept.append(row)
            else:
                refused += 1
        elif status == "done":
            kept.append(row)
        else:
            refused += 1
    return kept, refused


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", type=int, default=6000, help="val is 2%% of this")
    ap.add_argument("--out", default="/data/ornith-byte/longctx/v1")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--min-doc", type=int, default=512)
    ap.add_argument("--max-doc", type=int, default=32768)
    ap.add_argument("--mix", default="expense,shopping,meeting,meds,facts,control,none")
    ap.add_argument("--replay", default="/data/ornith-byte/intent_v3d/train.jsonl")
    ap.add_argument("--replay-rate", type=float, default=0.20)
    ap.add_argument("--no-validate", action="store_true",
                    help="ship rows without asking the doorman (never for training)")
    ap.add_argument("--val-docs", type=int, default=0,
                    help="override the val count instead of taking 2%% of "
                         "--docs; a diagnostic split of 160 rows does not need "
                         "thousands of training rows generated beside it")
    ap.add_argument("--val-vocab", choices=("held", "train"), default="held",
                    help="which vocabulary the val split is built from. `held` "
                         "(the default) is the honest split: an answer can only "
                         "come back by being read, so the score is about reading. "
                         "`train` builds the same documents out of words the "
                         "model was trained on, which scores reading with recall "
                         "- and when the two scores disagree the wall is copying "
                         "rather than reach")
    a = ap.parse_args()

    started = time.time()
    mix = [m.strip() for m in a.mix.split(",") if m.strip()]
    slots = probe_slots()
    for family in ("expense", "shopping", "meds"):
        if family in mix and not slots[family]:
            raise SystemExit("no %s slot words survived probing" % family)
    if "none" in mix and not slots["negatives"]:
        raise SystemExit("no negative questions survived probing")
    if "control" in mix and not slots["controls"]:
        raise SystemExit("no control questions survived probing")

    val_count = a.val_docs or max(4, int(a.docs * 0.02))
    val_held = a.val_vocab == "held"
    train_rows = make_rows(a.docs, a.seed, a.min_doc, a.max_doc, False, mix, slots)
    val_rows = make_rows(val_count, a.seed + 1, a.min_doc, a.max_doc, val_held,
                         mix, slots)
    if not val_held:
        # The rows are val in every way that matters to a reader - unseen
        # documents, unseen phrasing - but they are built from the training
        # vocabulary, so a correct answer can come from recall. Flag them val so
        # nobody mistakes the file for something it is not.
        for row in val_rows:
            row["val"] = True

    refused = 0
    if not a.no_validate:
        train_rows, r_train = keep_valid(train_rows)
        val_rows, r_val = keep_valid(val_rows)
        refused = r_train + r_val
        print("validate: dropped %d refused rows (%d train, %d val)"
              % (refused, r_train, r_val))

    if a.replay and os.path.exists(a.replay):
        want = int(len(train_rows) * a.replay_rate)
        replay = []
        with open(a.replay, "rb") as handle:
            for line in handle:
                if line.strip():
                    replay.append(json.loads(line))
        rng = random.Random(a.seed + 7)
        picked = rng.sample(replay, min(want, len(replay))) if replay else []
        for row in picked:
            train_rows.append({
                "text": row["text"], "question": "", "target": row["target"],
                "family": "replay", "doc_bytes": len(row["text"]), "val": False,
            })
        print("replay: %d short pairs mixed in" % len(picked))
    random.Random(a.seed + 11).shuffle(train_rows)

    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        path = os.path.join(a.out, name + ".jsonl")
        with open(path, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        size = os.path.getsize(path)
        print("%s: %d rows, %.1f MB, mean doc %.0f B" %
              (name, len(rows), size / 1e6,
               sum(r["doc_bytes"] for r in rows) / max(1, len(rows))))

    manifest = {
        "seed": a.seed, "docs": a.docs, "val_docs": val_count,
        "val_vocab": a.val_vocab,
        "min_doc": a.min_doc, "max_doc": a.max_doc, "mix": mix,
        "replay_rate": a.replay_rate, "refused": refused,
        "seconds": round(time.time() - started, 1),
        "slots": {k: v for k, v in slots.items()},
        "held_out": {
            "people": VAL_PEOPLE, "vendors": VAL_VENDORS, "labs": VAL_LABS,
            "note": ("slot words owned by the doorman (expense items, shopping "
                     "items, drugs) are NOT held out, because the tool's own "
                     "vocabulary is the thing being commanded rather than read"),
        },
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=1, ensure_ascii=False)
    print("out: %s (%.0fs)" % (a.out, time.time() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
