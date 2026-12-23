"""Official BFCL v3 adapter gates: calls map back, literals match the
official converters, and the overall arithmetic is the evaluator's."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bfcl_official as O  # noqa: E402
import bfcl_run as B  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        fails += 1


fn = {
    "name": "math.add",
    "description": "Add two numbers.",
    "parameters": {
        "type": "dict",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"},
            "label": {"type": "string"},
        },
        "required": ["a", "b"],
    },
}
spec, arg_map, dropped = B.build_spec(fn, 0, set(), ["math", "add"], {"math_add"})
specs = {"math.add": (spec, arg_map, dropped)}

# -- calls_from_result -------------------------------------------------------
result = {"status": "done", "tool": "math_add", "action": "create",
          "record": {"a": 2, "b": 3, "id": "b01", "owner": "u",
                     "tenant": "user:u", "space": "personal:u",
                     "acl": [], "valid_from": "2026-01-01T00:00:00"}}
calls = O.calls_from_result(result, specs)
gate("record envelope is not an argument",
     calls == [{"math.add": {"a": 2, "b": 3}}], calls)

compound = {"status": "done",
            "parts": [{"status": "done", "tool": "math_add",
                       "action": "create", "record": {"a": 1, "b": 2}},
                      {"status": "abstain", "reason": "no_route"},
                      {"status": "done", "tool": "math_add",
                       "action": "create", "record": {"a": 7, "b": 8}}]}
gate("a compound turn keeps every call in order",
     O.calls_from_result(compound, specs)
     == [{"math.add": {"a": 1, "b": 2}}, {"math.add": {"a": 7, "b": 8}}],
     O.calls_from_result(compound, specs))
gate("a non-create part is not a call",
     O.calls_from_result({"status": "done", "tool": "math_add",
                          "action": "show", "record": {"a": 1}}, specs)
     == [])

# -- value rendering ---------------------------------------------------------
gate("python values stay typed",
     O.render_value(3, "integer", "Python") == 3)
gate("js booleans are the converter's lowercase text",
     O.render_value(True, "Boolean", "JavaScript") == "true"
     and O.render_value(False, "Boolean", "JavaScript") == "false")
gate("js strings/arrays are js literals",
     O.render_value("x", "String", "JavaScript") == '"x"'
     and O.render_value([1, 2], "array", "JavaScript") == "[1, 2]",
     O.render_value([1, 2], "array", "JavaScript"))
gate("java arrays are java literals",
     O.render_value([1, 2], "Array", "Java")
     == "new Object[]{1, 2}", O.render_value([1, 2], "Array", "Java"))

# -- executable call strings -------------------------------------------------
text = O.format_call("mv", {"source": "a.pdf", "destination": "temp"})
parsed = {}
exec("def mv(source, destination):\n    return source, destination", parsed)
gate("a formatted call is executable and keeps its values",
     eval(text, parsed) == ("a.pdf", "temp"), text)
gate("quotes in a value survive the round trip",
     eval(O.format_call("mv", {"source": "it's.pdf"}),
          {"mv": lambda source: source}) == "it's.pdf")

# -- official overall arithmetic --------------------------------------------
scores = {
    "simple": {"accuracy": 0.5, "total_count": 4},
    "java": {"accuracy": 0.25, "total_count": 4},
    "javascript": {"accuracy": 0.0, "total_count": 4},
    "multiple": {"accuracy": 1.0, "total_count": 2},
    "parallel": {"accuracy": 0.5, "total_count": 2},
    "parallel_multiple": {"accuracy": 0.0, "total_count": 2},
    "irrelevance": {"accuracy": 1.0, "total_count": 3},
    "live_simple": {"accuracy": 0.5, "total_count": 4},
    "live_multiple": {"accuracy": 0.25, "total_count": 4},
    "live_parallel": {"accuracy": 1.0, "total_count": 1},
    "live_parallel_multiple": {"accuracy": 0.0, "total_count": 1},
    "live_irrelevance": {"accuracy": 0.75, "total_count": 8},
    "live_relevance": {"accuracy": 0.5, "total_count": 2},
    "multi_turn_base": {"accuracy": 0.25, "total_count": 4},
    "multi_turn_miss_func": {"accuracy": 0.0, "total_count": 4},
    "multi_turn_miss_param": {"accuracy": 0.5, "total_count": 4},
    "multi_turn_long_context": {"accuracy": 0.75, "total_count": 4},
}
got = O.aggregate(scores)
want = {
    "simple_ast_non_live": 0.25,
    "non_live": 0.55,
    "live": 0.55,
    "multi_turn": 0.375,
    "overall": 1.475 / 3,
}
for key, value in want.items():
    gate("official %s" % key, abs(got[key] - value) < 1e-9,
         (got[key], value))

# A missing category counts as 0 (the evaluator's N/A rule), not as dropped.
partial = O.aggregate({k: v for k, v in scores.items() if k != "java"})
gate("a missing category counts as zero in the unweighted mean",
     abs(partial["non_live"] - ((0.5 + 0.0 + 0.0) / 3 + 1.0 + 0.5 + 0.0
                               + 1.0) / 5) < 1e-9, partial["non_live"])

# -- category selection ------------------------------------------------------
saved = os.environ.get("BFCL_OFFICIAL_CATEGORIES")
os.environ["BFCL_OFFICIAL_CATEGORIES"] = "simple, irrelevance"
gate("category selection accepts commas",
     O._selected_categories() == ["simple", "irrelevance"],
     O._selected_categories())
os.environ["BFCL_OFFICIAL_CATEGORIES"] = "not_a_category"
try:
    O._selected_categories()
    refused = False
except SystemExit:
    refused = True
gate("an unknown category is refused", refused)
if saved is None:
    os.environ.pop("BFCL_OFFICIAL_CATEGORIES", None)
else:
    os.environ["BFCL_OFFICIAL_CATEGORIES"] = saved

# -- call fusion -------------------------------------------------------------
saved_fusion = os.environ.pop("BFCL_CALL_FUSION", None)
gate("call fusion is on by default", O._call_fusion_on() is True)
os.environ["BFCL_CALL_FUSION"] = "0"
gate("call fusion can be disabled by environment",
     O._call_fusion_on() is False)
os.environ["BFCL_CALL_FUSION"] = "1"
gate("call fusion reads an explicit enable", O._call_fusion_on() is True)
if saved_fusion is None:
    os.environ.pop("BFCL_CALL_FUSION", None)
else:
    os.environ["BFCL_CALL_FUSION"] = saved_fusion
gate("fusion only applies where one call is judged",
     O._expects_one_call("simple") and O._expects_one_call("multiple")
     and O._expects_one_call("java")
     and O._expects_one_call("live_multiple")
     and not O._expects_one_call("parallel")
     and not O._expects_one_call("parallel_multiple")
     and not O._expects_one_call("irrelevance")
     and not O._expects_one_call("live_relevance")
     and not O._expects_one_call("multi_turn_base"))

# -- clause splitting by function evidence -----------------------------------
def _specs(*names):
    return {n: ({"name": n.replace(".", "_")}, {}, []) for n in names}


pm = _specs("flight_book", "hotel_book")
gate("a conjunction naming another function splits",
     len(O.request_clauses(
         "Book a flight from Seattle to Boston with American Airlines and "
         "book a hotel in Boston for 4 nights.", pm)) == 2,
     O.request_clauses(
         "Book a flight from Seattle to Boston with American Airlines and "
         "book a hotel in Boston for 4 nights.", pm))
geom = _specs("rectangle.calculate_area", "circle.calculate_area")
gate("an argument list does not split",
     len(O.request_clauses(
         "Find the area of a rectangle with length 7 and breadth 3.", geom))
     == 1,
     O.request_clauses(
         "Find the area of a rectangle with length 7 and breadth 3.", geom))
gate("a single-function instance is never split",
     len(O.request_clauses("add 5 and 10", {"math.add": ({"name": "math_add"},
                                                       {}, [])})) == 1)
gate("a respectively list stays one request",
     len(O.request_clauses(
         "Play songs from Taylor Swift and Maroon 5, with 20 and 15 minutes "
         "respectively.", _specs("spotify.play"))) == 1)


# -- multi-turn plan state helpers -------------------------------------------
gate("the plan state organ is importable here", O.PS is not None)
gate("the multi-turn plan layer is off by default",
     O._plan_on() is False)
os.environ["REBAR_BFCL_PLAN_STATE"] = "1"
gate("the multi-turn plan layer opts in by environment",
     O._plan_on() is True)
os.environ.pop("REBAR_BFCL_PLAN_STATE")
quoted = O._plan_clauses(
    "Move 'final.report.pdf' to temp, then create the directory.")
gate("clauses split on sentence and then, not inside quotes",
     len(quoted) == 2 and any("final.report.pdf" in c for c in quoted),
     quoted)
gate("filler clauses of one word are dropped",
     O._plan_clauses("do it. ok. now move the file") == ["now move the file"]
     or all(len(c.split()) >= 2 for c in O._plan_clauses("do it. ok. now move the file")),
     O._plan_clauses("do it. ok. now move the file"))
gate("call matching reports order and multiset separately",
     O._calls_match(["f(x=1)", "g(y=2)"], ["f(x=1)", "g(y=2)"]) == (True, True)
     and O._calls_match(["g(y=2)", "f(x=1)"], ["f(x=1)", "g(y=2)"]) == (False, True)
     and O._calls_match([], ["f()"]) == (False, False))

# -- multi-turn turn scoring -------------------------------------------------
marks = [{}, {}, {}]
ex, ms, total = O.score_turns(
    [[["f(x=1)"], ["g(y=2)"]],          # two steps, exact order
     [["g(y=2)", "f(x=1)"]],            # right calls, wrong order
     []],                              # no calls for a turn with no truth
    [["f(x=1)", "g(y=2)"], ["f(x=1)", "g(y=2)"], []], marks)
gate("turn scoring flattens steps and counts exact/multiset/total",
     (ex, ms, total) == (2, 3, 3), (ex, ms, total))
gate("turn scoring annotates the report marks in place",
     marks[0]["exact"] is True and marks[1]["exact"] is False
     and marks[1]["multiset"] is True and marks[2]["want"] == [], marks)
fs_specs = {
    "filesystem_cd": ({"name": "filesystem_cd",
                       "description": "Change the current directory."}, {}, []),
    "filesystem_mkdir": ({"name": "filesystem_mkdir",
                          "description": "Create a directory."}, {}, []),
    "filesystem_mv": ({"name": "filesystem_mv",
                       "description": "Move a file to a destination."}, {}, []),
}
idx = O._turn_capabilities(fs_specs, tuple(sorted(fs_specs)))
best = idx.resolve(goal="create the directory")
gate("capability matching is by description, not by tool name",
     best and best[0][1].name == "filesystem_mkdir",
     [(round(s, 2), c.name) for s, c in best])
gate("a clause matching no tool resolves nothing",
     idx.resolve(goal="send an email") == [])

# -- continuation sets -------------------------------------------------------
gate("a continuation marker splits the later argument set",
     O.continuation_tails("Use 5 Tesla and 2 m2, then repeat with 10 seconds")
     == ["repeat with 10 seconds"],
     O.continuation_tails("Use 5 Tesla and 2 m2, then repeat with 10 seconds"))
gate("a request that opens with the marker has nothing to continue",
     O.continuation_tails("also find the area of a circle") == [])
gate("the head is not returned as a tail",
     all("5 Tesla" not in tail for tail in
         O.continuation_tails("Use 5 Tesla, another with 10 seconds")))
spec = {"parameters": {"required": ["b_field", "d_time"]}}
call = {"em_force": {"d_time": 10}}
O.inherit_required(call, {"em_force": {"b_field": 5, "d_time": 4}}, spec)
gate("an unstated required argument is inherited",
     call == {"em_force": {"d_time": 10, "b_field": 5}}, call)
opt = {"parameters": {"required": ["b_field"]}}
call = {"em_force": {"b_field": 7}}
O.inherit_required(call, {"em_force": {"b_field": 5, "unit": "tesla"}}, opt)
gate("an optional argument is not invented",
     call == {"em_force": {"b_field": 7}}, call)
gate("a tail of another function inherits nothing",
     O.inherit_required({"other": {"x": 1}}, {"em_force": {"b_field": 5}},
                        spec) == {"other": {"x": 1}})

print("BFCL-OFFICIAL-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
