"""Did the value come back, whatever else the row got wrong?

Whole-row exact is the right contract for the product and the wrong instrument
for this question. A row can be scored wrong because a day drifted, and a value
can be copied perfectly in a row that still fails. On the unseen-value control
the two answers came apart in a way that matters: the ablation rung reads 0.0%
exact while writing syllables in the shape of the new values - `fluoxetine`
becomes `skeandthoand` rather than `ibuprofen` - so substitution and invention
look identical under exact and mean opposite things about copying.

This reads a report written by `eval_intent.py` and asks the narrow question:
for every row whose target contains a scoring value from outside every trained
list, does the decoded text contain *that* value, byte for byte? It also
separates the case where the text names a different value from the pool
(`fluoxetine` -> `amlodipine`, still substitution) from the case where it names
something that is in no pool at all (invention), because a failure that produces
new words is not the same failure as one that produces old ones.

No model, no device: reports in, counts out. `--json` writes the same numbers.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import oov_rows as O  # noqa: E402

# Every value the scoring pool can contain, longest first so that "olive oil"
# is matched before any shorter value it contains.
VALUES = sorted({v for vals in O.EVAL.values() for v in vals}, key=len,
                reverse=True)
# Anything else the model could name instead of copying. Production replaces an
# unseen value with one it memorised from the corpus (`fluoxetine` ->
# `ibuprofen`), and the ablation invents a word of the right shape instead; both
# are failures, but they are different failures and the plan turns on which one
# is happening. So the corpus's own lists count as candidates for "named another
# value", restricted to four letters and up so a short word cannot match inside
# an unrelated one.
OTHER_VALUES = sorted(
    {v for vals in O.TRAIN.values() for v in vals}
    | set(O.D.MEDS) | set(O.D.SHOPPING_ITEMS) | set(O.D.PEOPLE)
    | set(O.D.BOOKS) | set(O.D.EXPENSE_ITEMS),
    key=len, reverse=True)
OTHER_VALUES = [v for v in OTHER_VALUES if len(v) >= 4]


def value_in(text, values):
    """The first of `values` that appears in `text` as a word, or None."""
    low = (text or "").lower()
    for value in values:
        if re.search(r"(?<![a-z])%s(?![a-z])" % re.escape(value.lower()), low):
            return value
    return None


def score(rows):
    seen = copied = other_pool = invented = missing = 0
    examples = {"copied": [], "other": [], "invented": []}
    for row in rows:
        want = row.get("want") or row.get("target") or ""
        got = row.get("got") or row.get("decoded") or ""
        value = value_in(want, VALUES)
        if value is None:
            missing += 1
            continue
        seen += 1
        if value_in(got, [value]):
            copied += 1
            if len(examples["copied"]) < 3:
                examples["copied"].append([want, got])
            continue
        if value_in(got, OTHER_VALUES):
            other_pool += 1
            if len(examples["other"]) < 3:
                examples["other"].append([want, got])
        else:
            invented += 1
            if len(examples["invented"]) < 3:
                examples["invented"].append([want, got])
    pct = lambda n: round(100.0 * n / seen, 1) if seen else None  # noqa: E731
    return {"rows": len(rows), "with_value": seen, "copied": copied,
            "copied_pct": pct(copied), "named_another_value": other_pool,
            "named_another_value_pct": pct(other_pool), "invented": invented,
            "invented_pct": pct(invented), "no_value_in_target": missing,
            "examples": examples}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reports", nargs="+", help="eval_intent.py report files")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = {}
    print("%-26s %6s %8s %8s %8s" % ("checkpoint", "n", "copied",
                                     "other", "invented"))
    for path in a.reports:
        try:
            report = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError) as err:
            print("%-26s unreadable: %s" % (os.path.basename(path), err))
            continue
        rows = report.get("detail") or report.get("examples") or []
        got = score(rows)
        label = report.get("tag") or os.path.basename(path)
        out[label] = got
        print("%-26s %6d %7s%% %7s%% %7s%%"
              % (label, got["with_value"], got["copied_pct"],
                 got["named_another_value_pct"], got["invented_pct"]))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
        print("wrote %s" % a.json)
    print("value-copy measured by exact string presence, not by whole-row match")


if __name__ == "__main__":
    main()
