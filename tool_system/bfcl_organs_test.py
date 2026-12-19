"""Gates for the distributive call planner and the adapter's record fan-out.

The planner turns one request that states several argument sets for the same
function into one call per set.  These gates use a fake engine so the
decision is tested without a tool server, plus the real adapter for the
record-to-call mapping.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bfcl_official as O  # noqa: E402
import bfcl_run as B  # noqa: E402
from core_py.handle_exec_parts.create import (  # noqa: E402
    CreateMixin, _distributable, _mask_bound, _stated)

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        fails += 1


# -- masking ---------------------------------------------------------------
masked = _mask_bound("5, 10 and 5.6", [5])
gate("a bound number is masked as a whole number",
     not re.search(r"(?<![\d.])5(?!\d|\.\d)", masked)
     and "10" in masked and "5.6" in masked, masked)
gate("container leaves are masked too",
     "aa" not in _mask_bound("aa and bb", [["aa", "bb"]])
     and "bb" not in _mask_bound("aa and bb", [["aa", "bb"]]),
     _mask_bound("aa and bb", [["aa", "bb"]]))

# -- stated ----------------------------------------------------------------
gate("a stated number passes", _stated(10, "of 5, 10 and 15"))
gate("a number never written fails", not _stated(2, "two numbers: 40 and 50"))
gate("an unstated enum default fails",
     not _stated("trapezoid", "using simpson method"))
gate("a container is stated leaf by leaf",
     _stated(["The Office", "Stranger Things"],
             "for 'The Office' and 'Stranger Things'"))

# -- distributable ---------------------------------------------------------
num_t = {"fields": {"n": "number@n"}, "field_meta": {}}
str_t = {"fields": {"city": "value@city"}, "field_meta": {}}
enum_t = {"fields": {"criterion": "value@criterion"},
          "field_meta": {"criterion": {"enum": ["gini", "entropy"]}},
          "multi_call": True}
gate("a repeated number is distributable",
     _distributable({"n": 10}, {"n": 5}, num_t))
gate("a changed free string is not distributable",
     not _distributable({"city": "London"}, {"city": "Paris"}, str_t))
gate("an unchanged field is shared context",
     _distributable({"city": "Paris"}, {"city": "Paris"}, str_t))
gate("a declared enum value is distributable",
     _distributable({"criterion": "entropy"}, {"criterion": "gini"}, enum_t))


# -- distribute_create -----------------------------------------------------
class Fake:
    _MULTI_CREATE_CAP = 8
    _multi_depth = 0

    def __init__(self, rounds):
        self.rounds = list(rounds)

    def extract(self, text, tool):
        return self.rounds.pop(0) if self.rounds else {}

    def _run_many(self, pieces, reads, tool, t, since):
        return {"parts": reads, "pieces": pieces}


def distribute(fake, text, t, fields):
    return CreateMixin._distribute_create(fake, text, "t", t, fields, None)


t_num = {"fields": {"n": "number@n"}, "field_meta": {}, "multi_call": True}
got = distribute(Fake([{"n": 10}, {"n": 15}]),
                 "factorial of 5, 10 and 15", t_num, {"n": 5})
gate("three stated numbers become three calls",
     got is not None and [p["n"] for p in got["parts"]] == [5, 10, 15], got)

got = distribute(Fake([{"n": 2}]), "two numbers: 40 and 50", t_num, {"n": 40})
gate("an unstated leftover number is not a second call", got is None, got)

got = distribute(Fake([{"city": "London"}]),
                 "from Paris to London", str_t, {"city": "Paris"})
gate("a changed free string is not a second call", got is None, got)

got = distribute(Fake([{"criterion": "entropy"}]),
                 "gini criterion ... entropy criterion", enum_t,
                 {"criterion": "gini"})
gate("a repeated enum is a second call",
     got is not None and len(got["parts"]) == 2, got)

no_opt = {"fields": {"n": "number@n"}, "field_meta": {}}
gate("a spec that did not opt in never distributes",
     distribute(Fake([{"n": 10}]), "5 and 10", no_opt, {"n": 5}) is None)

# -- adapter record expansion ----------------------------------------------
fn = {"name": "math.add", "description": "Add two numbers.",
      "parameters": {"type": "dict",
                     "properties": {"a": {"type": "integer"},
                                    "b": {"type": "integer"}}}}
spec, arg_map, dropped = B.build_spec(fn, 0, set(), ["math", "add"],
                                     {"math_add"})
specs = {"math.add": (spec, arg_map, dropped)}
part = {"status": "done", "tool": spec["name"], "action": "create",
        "records": [{"a": 1, "b": 2}, {"a": 3, "b": 4}],
        "record": {"a": 1, "b": 2}}
calls = O.calls_from_result(part, specs)
gate("one record per call", calls == [{"math.add": {"a": 1, "b": 2}},
                                     {"math.add": {"a": 3, "b": 4}}], calls)

print("BFCL-ORGANS-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
