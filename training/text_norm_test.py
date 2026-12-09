"""Gate: the product's comparison, pinned where both harnesses can see it.

`normalise` decides what counts as the same command, so if it drifts then every
accuracy number in this program changes meaning at once and no run would say so.
The rules are therefore written down as cases rather than left to a docstring:
case, runs of whitespace, trailing punctuation, an answer that is empty never
matching, and the bytes of a non-ASCII word surviving.

It needs no model and no device, so it runs in a second.
"""
import text_norm

FAILS = []


def gate(name, ok, detail=None):
    if ok:
        print("  -OK %s" % name)
    else:
        print("  -FAILED %s%s"
              % (name, "" if detail is None else " %r" % (detail,)))
        FAILS.append(name)


def main():
    same = [
        ("case and runs of whitespace",
         "schedule a meeting with Ruby on tomorrow at 9:30",
         "Schedule   a meeting with RUBY on tomorrow at 9:30"),
        ("a trailing period and padding",
         "add milk", "  add milk.  "),
        ("a colon inside a time",
         "schedule a meeting on tomorrow at 9:30",
         "schedule a meeting on tomorrow at 9:30."),
    ]
    for name, left, right in same:
        gate(name, text_norm.normalise(left) == text_norm.normalise(right),
             (text_norm.normalise(left), text_norm.normalise(right)))

    different = [
        ("different words differ", "add milk", "remove milk"),
        ("a number is not punctuation", "add 2 apples", "add apples"),
        ("word order matters", "add milk to the list",
         "add the list to milk"),
    ]
    for name, left, right in different:
        gate(name, text_norm.normalise(left) != text_norm.normalise(right),
             (text_norm.normalise(left), text_norm.normalise(right)))

    gate("no answer is not an answer", text_norm.normalise(None) == "")
    gate("an empty answer is not an answer", text_norm.normalise("") == "")
    gate("an empty answer never matches a target",
         text_norm.normalise("") != text_norm.normalise("add milk"))
    gate("a missing target never reads as a hit",
         text_norm.normalise(None) != text_norm.normalise("add milk"))
    gate("non-ascii survives", text_norm.normalise("café crème") == "café crème")
    gate("a bare period is nothing", text_norm.normalise(" . ") == "")
    gate("interior dots are content",
         text_norm.normalise("add 1.5 kg") == "add 1.5 kg")

    print("NORM-OK" if not FAILS else "NORM-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
