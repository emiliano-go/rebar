#!/usr/bin/env python3
"""Gates for the supervised latent-slot experiment inputs and arms."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%-62s %s %s" % (name, "ok" if ok else "FAIL",
                          detail if not ok else ""))


def row():
    return {
        "text": "rules:\nPT001 -> PT002",
        "question": "starting from PT001, give the final entity",
        "target": "PT002",
        "steps": ["PT001", "PT002"],
        "family": "proof",
        "level": 1,
    }


def main():
    try:
        import torch  # noqa: F401
        import latent_slots as L
    except Exception as exc:
        print("latent_slots: skipped, %s: %s" % (type(exc).__name__, exc))
        return 0
    r = row()
    gate("parse arms accepts slots and trace",
         L.parse_arms("slots2,slots4,slots8,trace")
         == [("slots", 2), ("slots", 4), ("slots", 8), ("trace", 0)])
    for bad in ("bogus", "slots0", "slots99"):
        try:
            L.parse_arms(bad)
            gate("parse arms refuses %r" % bad, False, "no exception")
        except ValueError:
            gate("parse arms refuses %r" % bad, True)
    gate("trace text is explicit and single-line",
         L.trace_text(r) == "PT001 PT002 => " and "\\n" not in L.trace_text(r))

    s = L.example(r, "slots", 2, 128)
    prefix = [256] + list(
        (r["text"] + "\n" + r["question"]).encode("utf-8")) + list(b"\ntool> ")
    gate("slot example is padded to seq with a seq-1 mask",
         s is not None and len(s["ids"]) == 128 and len(s["mask"]) == 127)
    gate("slot start is the prefix length and two slots precede the answer",
         s["start"] == len(prefix)
         and s["ids"][s["start"]:s["start"] + 2] == [0, 0])
    gate("first supervised prediction comes from the last slot",
         s["mask"][s["start"] - 1] == 0
         and s["mask"][s["start"] + 1] == 1)
    body = list(r["target"].encode("utf-8"))
    gate("answer mask covers target bytes and two terminators",
         sum(s["mask"]) == len(body) + 2
         and s["ids"][s["start"] + 2:s["start"] + 2 + len(body)] == body)
    gate("slot auxiliary targets follow the trace steps",
         s["targets"] == [1, 2]
         and L.example(r, "slots", 4, 128)["targets"] == [1, 2, 2, 2])
    gate("slot example is deterministic",
         L.example(r, "slots", 2, 128) == s)

    t = L.example(r, "trace", 0, 128)
    trace_body = list((L.trace_text(r) + r["target"]).encode("utf-8"))
    gate("trace example puts the explicit trace before the answer",
         t["start"] == len(prefix)
         and t["ids"][t["start"]:t["start"] + len(trace_body)] == trace_body
         and t["targets"] == [])
    gate("trace first prediction is the last prompt byte",
         t["mask"][t["start"] - 1] == 1
         and sum(t["mask"]) == len(trace_body) + 2)
    gate("a too-long example is rejected rather than truncated",
         L.example(r, "slots", 2, 8) is None)

    print("latent_slots_test: %s"
          % ("FAIL " + ", ".join(FAILS) if FAILS else "all gates ok"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
