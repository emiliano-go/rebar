"""Personal-memory span reader: grounded spans or abstention."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "organ", "consumer"))

from consumer_memory import memory_span  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


doc = ("### s000.md (text)\n# 2023/05/01\n\n"
       "User: I have read 220 pages of the book so far.\n"
       "Assistant: That is great progress.\n")
hit = memory_span("How many pages of the book have I read so far?", doc)
gate("a numeric personal fact extracts its quantity",
     hit is not None and hit[0] == "220", hit)

doc2 = ("### s001.md (text)\n# 2023/06/01\n\n"
        "User: I completed a degree in Business Administration at the "
        "state university.\n")
hit2 = memory_span(
    "What degree did I complete in Business Administration at the "
    "state university?", doc2)
gate("an explicit degree phrase extracts its value",
     hit2 is not None and hit2[0] == "Business Administration", hit2)

gate("a non-personal document question is left to normal routing",
     memory_span("What is France a region of?",
                 "User: France is a region of Europe.\n") is None)
gate("a short personal question without enough evidence abstains",
     memory_span("What is my degree?",
                 "User: I completed a degree in Business Administration.\n")
     is None)

print("QA-MEMORY-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
