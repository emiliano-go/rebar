"""Bare decline vocabulary accepts explicit refusal words."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_py.shared import pure_confirm, pure_decline  # noqa: E402
from core_py.shared_words import DOCS_NO  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


for word in ("decline", "deny", "reject", "dismiss"):
    gate("bare %s is a decline" % word, pure_decline(word))
    gate("%s is in the docs no vocabulary" % word, word in DOCS_NO)
    gate("%s never confirms" % word, not pure_confirm(word))

gate("a decline with extra content is not a bare decline",
     not pure_decline("decline and add milk"))
gate("ordinary confirmation still confirms", pure_confirm("confirm"))
gate("ordinary decline still declines", pure_decline("never mind"))

print("DECLINE-VOCAB-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
