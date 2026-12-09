"""The copy control's missing half: edits and deletes of values nobody taught.

`val_oov.jsonl` asks whether a value the model never saw comes back, but every row
in it creates something. An edit or a delete of an unseen item is dropped when the
corpus is drawn, because a store cannot resolve an operation on an item it has
never held - so the copy question has only ever been asked in the frame that is
easiest to copy, the one where the value arrives as a new object to be admitted.

Copying matters *more* in an edit. A create names something new, and a wrong name
is visible on the list the moment it lands. An edit changes an item that is
already there, it looks like it worked, and the person confirms a proposal that
names the item the decoder chose rather than the one they said. That is the same
substitution the organ refuses (`_copy_ok`), reached from the other side.

So these rows are admitted by construction rather than by the doorman - the
doorman's objection ("nothing on the list matches") is exactly the property that
makes the row worth scoring - and they are measured on what the decoder emitted:
exact against the sentence, and whether the value's bytes came back. What the
engine does with them afterwards is a separate question, not measured here.

Two modes, both needing no store:

    python3 oov_edit.py --write                 # draw the control
    REBAR_INTENT_CKPT=... python3 oov_edit.py --score --ckpt <path>

`--stub echo|none|substitute` replaces the model so the instrument itself can be
gated without one: a metric that reads 100% on a decoder that returns the text and
0% on one that returns nothing is measuring copying rather than luck.
"""
import argparse
import importlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import copy_metric as CM  # noqa: E402  (the same word-boundary test)
import intent_data as D  # noqa: E402
import oov_rows as O  # noqa: E402

OUT = "/data/ornith-byte/intent/val_oov_edit.jsonl"

# The two canonicals that change an item rather than add one. Everything else in
# the corpus either creates, queries or records, and those are already covered.
KINDS = (("oov-edit", "mark {a} as bought"),
         ("oov-delete", "remove {a} from my shopping list"))


def bases_of(canon):
    """The phrasings that reach a canonical, from the corpus's own table."""
    for declared, bases in D.CANONICALS:
        if declared == canon:
            return list(bases)
    return [canon]


def build(n, seed):
    """`n` rows split evenly between edits and deletes of unseen values.

    Every value comes from the scoring pool, which is disjoint from the training
    pool, and the pool is small enough that pairs are checked as they are drawn:
    a value taught by another row of this same control would turn a copy into a
    recall and the number would not mean what it says.
    """
    rng = random.Random(seed)
    values = list(O.EVAL["a"])
    rows, seen = [], set()
    kinds = [k for k, _canon in KINDS]
    tries = 0
    while len(rows) < n and tries < n * 200:
        tries += 1
        kind, canon = KINDS[len(rows) % len(KINDS)]
        value = rng.choice(values)
        base = rng.choice(bases_of(canon))
        text = base.format(**{slot: value for slot in
                              ("a", "n", "b", "p", "d", "t", "m", "bk", "c", "v")})
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text,
                     "target": canon.format(**{slot: value for slot in
                                               ("a", "n", "b", "p", "d", "t",
                                                "m", "bk", "c", "v")}),
                     "value": value,
                     "kind": kind})
    return rows


def score(rows, decode):
    """Exact against the sentence, whether the value's bytes came back, and when
    they did not, which failure took their place.

    A copy rate on its own cannot tell a decoder that declined from one that wrote
    a memorised item instead, and in an edit those are opposite outcomes: the first
    leaves the person's list alone, the second proposes deleting or checking off
    something they never mentioned. So a memorised value in the wrong place is
    counted as its own column rather than folded into "not copied".
    """
    out = {"n": 0, "answered": 0, "exact": 0, "copied": 0, "named_other": 0,
           "declined": 0, "by_kind": {}}
    for row in rows:
        got = decode(row["text"]) or ""
        want = row["target"]
        kind = row["kind"]
        bucket = out["by_kind"].setdefault(
            kind, {"n": 0, "answered": 0, "exact": 0, "copied": 0,
                   "named_other": 0, "declined": 0})
        copied = CM.value_in(got, [row["value"]]) is not None
        named = (not copied) and CM.value_in(got, CM.OTHER_VALUES) is not None
        declined = got.strip().lower() in ("", "none")
        for target in (out, bucket):
            target["n"] += 1
            if got.strip():
                target["answered"] += 1
            if got.strip() == want.strip():
                target["exact"] += 1
            if copied:
                target["copied"] += 1
            if named:
                target["named_other"] += 1
            if declined:
                target["declined"] += 1
    for target in [out] + list(out["by_kind"].values()):
        n = max(1, target["n"])
        target["exact_pct"] = round(100.0 * target["exact"] / n, 1)
        target["copied_pct"] = round(100.0 * target["copied"] / n, 1)
        target["answered_pct"] = round(100.0 * target["answered"] / n, 1)
        target["named_other_pct"] = round(100.0 * target["named_other"] / n, 1)
        target["declined_pct"] = round(100.0 * target["declined"] / n, 1)
    return out


def stub(name):
    """A decoder that is wrong in a known way, for gating the instrument."""
    if name == "echo":
        return lambda text: text
    if name == "none":
        return lambda text: ""
    if name == "substitute":
        # what production used to do: a memorised value in place of the new one.
        # Replaced by pattern rather than by token, because a value followed by a
        # comma is the same value and a stub that misses it makes the instrument
        # look better than it is.
        def swapped(text):
            out = text
            for value in sorted(O.EVAL["a"], key=len, reverse=True):
                out = re.sub(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(value),
                             "milk", out, flags=re.IGNORECASE)
            return out
        return swapped
    raise SystemExit("unknown stub %r" % name)


def real(ckpt):
    """The shipped decoder, pointed at one checkpoint."""
    os.environ["REBAR_DECODER"] = "1"
    if ckpt:
        os.environ["REBAR_INTENT_CKPT"] = ckpt
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "tool_system")))
    if "intent_decoder" in sys.modules:
        mod = importlib.reload(sys.modules["intent_decoder"])
    else:
        import intent_decoder as mod
    mod.warm()
    return mod.decode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="draw the control")
    ap.add_argument("--score", action="store_true", help="measure a checkpoint")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rows", default=OUT)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--stub", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.write:
        rows = build(a.n, a.seed)
        os.makedirs(os.path.dirname(a.rows) or ".", exist_ok=True)
        with open(a.rows, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = {}
        for row in rows:
            counts[row["kind"]] = counts.get(row["kind"], 0) + 1
        print("oov-edit: %d rows %s -> %s"
              % (len(rows), dict(sorted(counts.items())), a.rows))
        print("  sample: %r -> %r" % (rows[0]["text"], rows[0]["target"]))
        return 0
    if a.score:
        rows = [json.loads(line) for line in open(a.rows, encoding="utf-8")]
        decode = stub(a.stub) if a.stub else real(a.ckpt)
        report = score(rows, decode)
        report["rows"] = a.rows
        report["ckpt"] = a.ckpt or None
        report["stub"] = a.stub or None
        if a.json:
            print(json.dumps(report, sort_keys=True))
        else:
            print("%s  (%d rows)"
                  % (os.path.basename(a.ckpt) if a.ckpt else
                     ("stub:" + a.stub), report["n"]))
            for kind, bucket in sorted(report["by_kind"].items()):
                print("  %-11s n=%-3d copied %5.1f%%  named-other %5.1f%%  "
                      "declined %5.1f%%  exact %5.1f%%"
                      % (kind, bucket["n"], bucket["copied_pct"],
                         bucket["named_other_pct"], bucket["declined_pct"],
                         bucket["exact_pct"]))
            print("  overall     copied %5.1f%%  named-other %5.1f%%  "
                  "declined %5.1f%%"
                  % (report["copied_pct"], report["named_other_pct"],
                     report["declined_pct"]))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
