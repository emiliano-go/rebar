"""Value memory: unit gates.

Run from the repo root:
    python core_py/value_memory_test.py

Exit 0 iff every gate passes.
"""
import sys

sys.path.insert(0, "core_py")

from value_memory import ValueMemory  # noqa: E402

GATES = []


def gate(name, cond, detail=""):
    GATES.append((name, bool(cond)))
    print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", detail),
          flush=True)


mem = ValueMemory()
mem.remember('{"reservation_id": "EHGLP3", "user_id": "emma_1", '
             '"flights": [{"flight_number": "HAT156"}]}')
gate("top-level scalar is remembered", mem.candidates("reservation_id") == ["EHGLP3"])
gate("nested scalar is remembered", mem.candidates("flight_number") == ["HAT156"])

args = {}
missing = mem.fill(args, ["reservation_id"])
gate("a unique value fills the argument", args == {"reservation_id": "EHGLP3"})
gate("the filled argument is no longer missing", missing == [])

mem.remember('{"id": "A1"}')
mem.remember('{"id": "A2"}')
args = {}
missing = mem.fill(args, ["id"])
gate("an ambiguous value is refused", args == {} and missing == ["id"])

mem2 = ValueMemory()
mem2.remember('{"id": "W2378156"}')
args = {}
mem2.fill(args, ["order_id"])
gate("a suffix key feeds a longer argument name",
     args == {"order_id": "W2378156"})

mem3 = ValueMemory()
mem3.remember('{"reservation_id": "EHGLP3", "id": "W2378156"}')
gate("an exact key wins over a suffix key",
     mem3.candidates("reservation_id") == ["EHGLP3"])

mem4 = ValueMemory()
mem4.remember("not json at all")
gate("unstructured text is ignored", mem4.values == {})

bad = [n for n, ok in GATES if not ok]
print("\n%d/%d gates passed" % (len(GATES) - len(bad), len(GATES)))
sys.exit(1 if bad else 0)
