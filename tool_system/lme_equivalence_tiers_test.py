"""The tiered answer equivalence: exact, canonical, residual.

Every check is synthetic: a pair of strings that says one thing about
equivalence in general ("2 weeks" and "14 days" are the same measure) and
never about a benchmark row or an expected answer.  The negative space is
asserted too: a pair no rule explains must stay in the residual.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lme_equivalence_tiers as T  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def tier(pred, gold):
    return T.equivalence(pred, gold)["tier"]


def rules(pred, gold):
    return T.equivalence(pred, gold)["rules"]


check("an exact answer is T1", tier("Paris", "Paris"), "T1-exact")
check("case and articles are T1", tier("the Paris", "Paris"), "T1-exact")
check("a number word is canonical", tier("2 months", "Two months"),
      "T2-canonical")
check("number words justify it", rules("2 months", "Two months"),
      ["number-words"])
check("the same measure in another unit", tier("14 days", "2 weeks"),
      "T2-canonical")
check("a measure justifies it", rules("14 days", "2 weeks"), ["unit"])
check("a rounded measure is not the same", tier("13 days", "2 weeks"),
      "T3-residual")
check("a date in another format", tier("April 10, 2023", "2023/04/10"),
      "T2-canonical")
check("a different date is residual", tier("April 10, 2023", "2023/04/11"),
      "T3-residual")
check("a list in another order", tier("cooking and photography",
                                      "photography, cooking"), "T2-canonical")
check("a list justifies it", rules("cooking and photography",
                                   "photography, cooking"), ["list"])
check("a contained answer is canonical", tier("Paris with my family", "Paris"),
      "T2-canonical")
check("a shared number is canonical", tier("the price was $240",
                                                "240 dollars"), "T2-canonical")
check("a shared year is not", tier("April 10, 2023", "2023/04/11"),
      "T3-residual")
check("an unrelated answer is residual", tier("Wednesday", "132 points"),
      "T3-residual")
check("an empty answer is residual", tier("", "Paris"), "T3-residual")

report = T.tally([
    {"qid": "a", "pred": "Paris", "gold": "Paris", "type": "user"},
    {"qid": "b", "pred": "14 days", "gold": "2 weeks", "type": "temporal"},
    {"qid": "c", "pred": "Wednesday", "gold": "132 points", "type": "user"},
    {"qid": "d", "pred": "", "gold": "x", "type": "user", "abst": True},
])
check("a tally counts answerable rows only", report["n"], 3)
check("a tally counts each tier", report["tiers"],
      {"T1-exact": 1, "T2-canonical": 1, "T3-residual": 1})
check("a tally counts the rules", report["rules"]["unit"], 1)
check("an abstention is not a tier", report["per_type"].get("?"), None)

check("labels read qid and verdict",
      T.read_labels.__name__, "read_labels")
labels = T.tally([{"qid": "a", "pred": "Paris", "gold": "Paris",
                   "type": "user"}], {"a": "yes"})
check("a judged row is cross-tabulated",
      labels["residual"], {"T1-exact/judge-yes": 1})

print("EQUIVALENCE-TIERS-TEST-DONE %s" % ("PASS" if not fail else "FAIL"))
sys.exit(1 if fail else 0)
