"""UTF-8 FSM regression tests for grammar.py.

Both FSMs accept real UTF-8 in value slots via strict continuation
tracking: a lead byte (C2-F4) demands exactly its continuation bytes
(80-BF); the value state only resumes (and may terminate or hand over)
after a complete sequence. Broken sequences are unrepresentable:
lone continuation bytes, truncation at EOT, overlong encodings
(C0/C1), and F5+ all reject.

No torch needed - pure FSM. Run: python3 grammar_utf8_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grammar  # noqa: E402

fail = 0


def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1


def feed_bytes(fsm, bs):
    """Raw-byte feed from a clean state: reset, byte-at-a-time, accepts()."""
    fsm._reset()
    for b in bs:
        if not fsm.step(b):
            return False
    return fsm.accepts()


# --- battery grammar ---------------------------------------------------
bg = grammar.Grammar(["add {item} to my shopping list",
                      "remember that {fact}"])
chk("battery: utf8 item accepted",
    bg.feed("add Beyoncé's café to my shopping list"))
chk("battery: utf8 fact value accepted",
    bg.feed("remember that my dentist is Señor García"))

# mid-slot raw-byte rejections on "add {a} to my shopping list"
pre, post = "add ".encode(), " to my shopping list".encode()
chk("battery: lone continuation byte rejected mid-slot",
    not feed_bytes(bg, pre + b"caf\xa9" + post))
chk("battery: overlong C0 rejected mid-slot",
    not feed_bytes(bg, pre + b"caf\xc0\xa9" + post))
chk("battery: F5 lead rejected mid-slot",
    not feed_bytes(bg, pre + b"caf\xf5\xa9\x81\x81" + post))
# slot-at-end template: sequence truncated at EOT must not accept
end_pre = "remember that my dentist is ".encode()
chk("battery: truncated sequence at EOT not accepting",
    not feed_bytes(bg, end_pre + b"Caf\xc3"))
chk("battery: complete 2-byte sequence at EOT accepts",
    feed_bytes(bg, end_pre + b"Caf\xc3\xa9"))

# --- bench grammar -----------------------------------------------------
bench = grammar.BenchGrammar([{
    "verb": "calculate", "name": "get_weather", "handle": "get_weather",
    "anchors": {"city": "city"},
}])
P = b"calculate get_weather get_weather "
chk("bench: 2-byte value accepted (café)",
    feed_bytes(bench, P + b"city Caf\xc3\xa9"))
chk("bench: 3-byte value accepted (em-dash)",
    feed_bytes(bench, P + b"city caf\xc3\xa9 \xe2\x80\x94"))
chk("bench: 4-byte value accepted (emoji)",
    feed_bytes(bench, P + b"city caf\xc3\xa9 \xf0\x9f\x98\x80"))
chk("bench: lone continuation rejected",
    not feed_bytes(bench, P + b"city caf\xa9"))
chk("bench: truncation at EOT rejected",
    not feed_bytes(bench, P + b"city Caf\xc3"))
chk("bench: truncation at pair separator rejected",
    not feed_bytes(bench, P + b"city Caf\xc3, city x"))
chk("bench: wrong continuation count rejected",
    not feed_bytes(bench, P + b"city caf\xe1\x80 "))  # E1 needs 2, got 1
chk("bench: overlong C0 rejected",
    not feed_bytes(bench, P + b"city Caf\xc0\xa9"))
chk("bench: F5+ rejected",
    not feed_bytes(bench, P + b"city Caf\xf5\x80\x80\x80"))

print("GRAMMAR-UTF8-%s fail=%d" % ("DONE" if fail == 0 else "FAIL", fail))
sys.exit(1 if fail else 0)
