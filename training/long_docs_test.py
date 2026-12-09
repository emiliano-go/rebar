"""Gates for the document shapes that exist to stop a stage flattering itself.

Single-needle retrieval saturates (RULER, plan section 3): past a point every model
finds the one line and the column stops separating anything. The three harder
shapes only separate models if they keep their properties, and each property fails
silently -- the corpus still generates, the eval still prints a percentage, and the
number means something else:

  1. Aggregation: the sum must appear nowhere in the document. Three of
     twenty-three rows leaked their own total into a filler amount or a reference
     number, and a leaked total is a single needle that scores without summing.
  2. Multi-needle: several invoices and a question naming one, so the answer's
     total must occur exactly once and no decoy may equal it.
  3. Multi-hop: the two halves must be farther apart than the smallest window a
     stage is allowed to claim, or a 128-byte model sees both halves at once and
     the shape measures neighbourhood rather than carry. Paragraph depth was a poor
     proxy: 45% and 55% of a short document's paragraphs turned out to be 75 bytes
     apart.
  4. The question must not contain the value it asks for, in any family, or the row
     is answerable without reading the document at all.

Then the split integrity the val score rests on: a val row is built from the
held-out vocabulary, so a val target never contains a training name -- otherwise a
score is recall wearing reading's name.

The suite is hermetic on purpose: slots come from the module's own candidate lists
rather than the live doorman, so a corpus can be checked without a running organ.
Whether a target *resolves* is a separate property, checked at generation time by
keep_valid.
"""

import collections
import json
import os
import re

import long_docs as L

FAILS = []
PER_FAMILY = 120
MIN_DOC, MAX_DOC = 512, 8192
CORPORA = "/data/ornith-byte/longctx"


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


def slots():
    """The vocabularies, without asking a live doorman for permission."""
    return {
        "expense": list(L.EXPENSE_CANDIDATES),
        "shopping": list(L.SHOPPING_CANDIDATES),
        "meds": list(L.MED_CANDIDATES),
        "people_train": list(L.TRAIN_PEOPLE),
        "people_val": list(L.VAL_PEOPLE),
        "controls": list(L.CONTROL_CANDIDATES),
        "negatives": list(L.NEGATIVE_CANDIDATES),
    }


def rows_for(family, count=PER_FAMILY, seed=7, val=True):
    return L.make_rows(count, seed, MIN_DOC, MAX_DOC, val, [family], slots())


def main():
    print("long documents: the properties that make the harder shapes mean "
          "anything")

    by_family = {}
    for family in L.FAMILIES:
        by_family[family] = rows_for(family)
    gate("every family in FAMILIES generates the rows asked for",
         all(len(rs) == PER_FAMILY for rs in by_family.values()),
         {f: len(rs) for f, rs in by_family.items()})

    # 1. An aggregation whose total is in the text is not an aggregation.
    agg = by_family["agg"]
    leaked = [r["target"] for r in agg if r["values"] and r["values"][0] in r["text"]]
    gate("no aggregation states its own total", not leaked, leaked[:3])
    gate("and says so, so a reader can tell the two apart",
         all(r["values_in_doc"] is False for r in agg),
         [r["values_in_doc"] for r in agg if r["values_in_doc"] is not False])

    # 2. A multi-needle document needs more than one needle, and the answer must
    # be the only one of its kind or the question does not select anything.
    multi = by_family["multi"]
    bad_multi = []
    for r in multi:
        totals = re.findall(r"Total (\d+)", r["text"])
        want = (r["values"] or [None])[0]
        if len(totals) < 2 or totals.count(want) != 1 or len(set(totals)) < 2:
            bad_multi.append((len(totals), want, totals.count(want)))
    gate("every multi-needle document holds several invoices", not bad_multi,
         bad_multi[:3])
    gate("and exactly one of them totals the answer", not bad_multi, bad_multi[:3])

    # 3. A hop whose halves are close together is a single needle with two names.
    hop = by_family["hop"]
    gaps, unpaired = [], []
    for r in hop:
        a = r["text"].find("Signed off by")
        b = r["text"].find("came to")
        if a < 0 or b < 0:
            unpaired.append(r["target"])
        else:
            gaps.append(abs(b - a))
    gate("every multi-hop document carries both halves", not unpaired,
         unpaired[:3])
    gate("and places them further apart than %d bytes" % L.HOP_SEPARATION,
         bool(gaps) and min(gaps) >= L.HOP_SEPARATION,
         {"min_gap": min(gaps) if gaps else None,
          "floors": L.HOP_SEPARATION})

    # 4. A question that contains its own answer measures nothing at all.
    leaks = []
    for family, rs in by_family.items():
        for r in rs:
            for value in r["values"] or []:
                if value and value in r["question"]:
                    leaks.append((family, r["question"], value))
    gate("no question contains the value it asks for", not leaks, leaks[:3])

    # Split integrity: the val score is reading only while the vocabularies stay
    # apart, and a train name in a val target would make it recall.
    train_names = [n for n in L.TRAIN_PEOPLE if len(n) > 3]
    val_rows = [r for rs in by_family.values() for r in rs]
    bleed = [r["target"] for r in val_rows
             if any(n in r["target"] for n in train_names)]
    gate("no val target contains a training name", not bleed, bleed[:3])
    train_rows = rows_for("meeting", count=40, seed=11, val=False)
    gate("and no train target contains a held-out name",
         not [r["target"] for r in train_rows
              if any(n in r["target"] for n in L.VAL_PEOPLE if len(n) > 3)],
         [r["target"] for r in train_rows][:3])

    # The answer offset is what lets a report separate "cannot read" from "was
    # never shown", so it has to be absent exactly where there is no answer.
    pointing = [f for f, rs in by_family.items() if f not in ("control", "none")
                and any(r["answer_at"] is None for r in rs)]
    gate("every answerable row records where its answer starts", not pointing,
         pointing)
    gate("and no unanswerable row pretends to have one",
         all(r["answer_at"] is None for f in ("control", "none")
             for r in by_family[f]))

    # A target with a newline in it cannot be written by the shipped grammar, and
    # a document shorter than its floor never exercised the length it names.
    multiline = [r["target"] for rs in by_family.values() for r in rs
                 if "\n" in r["target"]]
    gate("every canonical target is a single line", not multiline, multiline[:3])
    short = [r["doc_bytes"] for rs in by_family.values() for r in rs
             if r["doc_bytes"] < MIN_DOC]
    gate("every document reaches the requested length", not short, short[:5])

    # A family whose answer comes from a handful of options is answered by a
    # constant, and the reach split measured exactly that: facts drew its notice
    # period from four values, so 7 of 21 val rows shared one target and the
    # family was excluded as guessable while the corpus still generated and the
    # column still printed a percentage. The check is the modal share, which is the
    # question the exclusion asks, not whether any two rows collide - collisions
    # are arithmetic, and control has three canonical commands on purpose.
    modal = {f: collections.Counter(r["target"] for r in rs).most_common(1)[0][1]
             / float(len(rs)) for f, rs in by_family.items()}
    gate("no answerable family is answerable by a constant",
         all(share < 0.15 for f, share in modal.items()
             if f not in ("control", "none")),
         {f: round(v, 3) for f, v in modal.items()})

    # An ablation's premise is that only the variable under test moved. The value
    # corpus exists so a stage can be trained on the bytes that were read instead
    # of on the sentence around them, and the contrast against the previous stage
    # is the loss *only* while the documents are the same documents - the
    # generation is deterministic per seed, but each split was written by a
    # separate run and a regenerated one would move the rows without moving a
    # line of the trainer.
    base = os.path.join(CORPORA, "v3", "val.jsonl")
    values = os.path.join(CORPORA, "v4", "val.jsonl")
    if os.path.exists(base) and os.path.exists(values):
        with open(base, encoding="utf-8") as handle:
            before = [json.loads(line) for line in handle if line.strip()]
        with open(values, encoding="utf-8") as handle:
            after = [json.loads(line) for line in handle if line.strip()]
        fields = ("text", "question", "target", "family", "answer_at")
        same = (len(before) == len(after) and all(
            tuple(a.get(f) for f in fields) == tuple(b.get(f) for f in fields)
            for a, b in zip(before, after)))
        gate("the value corpus is the base corpus and not a regeneration", same,
             (len(before), len(after)))
        gate("and every value row says what had to be read for it",
             all("values" in row for row in after))
    else:
        # A gate that quietly disappears on a machine without corpora is a gate
        # nobody can tell is missing, so the absence is printed like a skip.
        print("  %-64s %s" % ("the value corpus matches the base corpus", "skip"))
        print("       no corpora at %s" % CORPORA)

    print()
    if FAILS:
        print("LONGDOCS-FAILED: %d gate(s)" % len(FAILS))
        return 1
    print("LONGDOCS-OK: 0 gate(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
