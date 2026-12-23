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

# -- declared-type literal rendering ----------------------------------------
# The converter is the authority; these pin the spellings it parses per type.
gate("java numeric suffixes follow the declared type",
     O.render_value(3, "long", "Java") == "3L"
     and O.render_value(2.5, "float", "Java") == "2.5f"
     and O.render_value(5.0, "integer", "Java") == "5",
     [O.render_value(3, "long", "Java"),
      O.render_value(2.5, "float", "Java"),
      O.render_value(5.0, "integer", "Java")])
gate("java booleans normalize yes/no to the converter's words",
     O.render_value("yes", "boolean", "Java") == "true"
     and O.render_value("no", "boolean", "Java") == "false")
gate("an ArrayList quotes String elements, an Array does not",
     O.render_value(["a", "b"], "ArrayList", "Java", nested_type="String")
     == 'new ArrayList<Object>(Arrays.asList("a", "b"))'
     and O.render_value(["a", "b"], "Array", "Java", nested_type="String")
     == "new Object[]{a, b}",
     [O.render_value(["a", "b"], "ArrayList", "Java", nested_type="String"),
      O.render_value(["a", "b"], "Array", "Java", nested_type="String")])
gate("container elements carry their nested numeric type",
     O.render_value([1, 2], "ArrayList", "Java", nested_type="long")
     == "new ArrayList<Object>(Arrays.asList(1L, 2L))"
     and O.render_value([1, 2], "Array", "Java", nested_type="float")
     == "new Object[]{1f, 2f}",
     [O.render_value([1, 2], "ArrayList", "Java", nested_type="long"),
      O.render_value([1, 2], "Array", "Java", nested_type="float")])
gate("a Java map is the converter's HashMap literal",
     O.render_value({"k": 1, "s": "v", "b": True}, "HashMap", "Java")
     == 'new HashMap<String, Object>() {{ put("k", 1); put("s", "v"); '
        'put("b", true); }}',
     O.render_value({"k": 1, "s": "v", "b": True}, "HashMap", "Java"))
gate("js bigints carry n and floats avoid exponents",
     O.render_value(12, "Bigint", "JavaScript") == "12n"
     and O.render_value(1e-07, "float", "JavaScript") == "0.0000001",
     [O.render_value(12, "Bigint", "JavaScript"),
      O.render_value(1e-07, "float", "JavaScript")])
gate("js array elements follow the nested type",
     O.render_value([1, 2], "array", "JavaScript", nested_type="Bigint")
     == "[1n, 2n]",
     O.render_value([1, 2], "array", "JavaScript", nested_type="Bigint"))

# -- the official converters read what we render ---------------------------
try:
    from bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter \
        import java_type_converter
    from bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter \
        import js_type_converter
except ImportError:
    java_type_converter = js_type_converter = None
if java_type_converter is not None:
    java_cases = [
        (5, "integer", None, 5), ("42", "integer", None, 42),
        (5.0, "integer", None, 5), (123, "long", None, 123),
        (3.14, "float", None, 3.14), (3, "float", None, 3.0),
        (3.14, "double", None, 3.14), (True, "boolean", None, True),
        ("yes", "boolean", None, True), ("abc", "String", None, "abc"),
        (["a", "b"], "ArrayList", "String", ["a", "b"]),
        ([1, 2], "ArrayList", "integer", [1, 2]),
        ([1, 2], "Array", "long", [1, 2]),
        ([True, False], "ArrayList", "boolean", [True, False]),
        ({"a": 1, "b": "x", "c": True}, "HashMap", None,
         {"a": 1, "b": "x", "c": True}),
    ]
    bad = []
    for value, declared, nested, want in java_cases:
        text = O.render_value(value, declared, "Java", nested_type=nested)
        got = (java_type_converter(text, declared, nested) if nested
               else java_type_converter(text, declared))
        if got != want:
            bad.append((value, declared, nested, text, got, want))
    gate("official java converter reads every rendered literal", not bad, bad)
    js_cases = [
        ("abc", "String", None, "abc"), (5, "integer", None, 5),
        (5.0, "integer", None, 5), (3.14, "float", None, 3.14),
        (1e-07, "float", None, 1e-07), (12, "Bigint", None, 12),
        (True, "Boolean", None, True),
        (["a", "b"], "array", "String", ["a", "b"]),
        ([1, 2], "array", "Bigint", [1, 2]),
        ([True, False], "array", "Boolean", [True, False]),
        ({"a": 1, "b": "x", "c": True}, "dict", None,
         {"a": 1, "b": "x", "c": True}),
    ]
    bad = []
    for value, declared, nested, want in js_cases:
        text = O.render_value(value, declared, "JavaScript", nested_type=nested)
        got = (js_type_converter(text, declared, nested) if nested
               else js_type_converter(text, declared))
        if got != want:
            bad.append((value, declared, nested, text, got, want))
    gate("official js converter reads every rendered literal", not bad, bad)
else:
    print("SKIP official converters are not importable here")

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

# -- neural shortlist: normalisation and a visible failure ------------------
import contextlib  # noqa: E402
import io  # noqa: E402
import organ.function_call_head as _fch  # noqa: E402


class _FakeHead:
    def __init__(self, ranking=(), error=None):
        self.ranking = list(ranking)
        self.error = error
        self.seen = None

    def rank(self, query, specs):
        self.seen = list(specs)
        if self.error:
            raise self.error
        return [(n, s) for n, s in self.ranking if n in specs]


_saved_head = _fch.get_function_call_head
_raw = {"alpha.tool": {"name": "alpha_tool", "description": "Alpha."},
        "beta.tool": {"name": "beta_tool", "description": "Beta."}}
O._reset_neural_shortlist_stats()
_fch.get_function_call_head = lambda: _FakeHead(
    [("beta.tool", 1.0), ("alpha.tool", 0.5)])
got = O._neural_tool_shortlist("beta please", _raw, "simple")
gate("the neural shortlist normalises raw function dicts",
     got == ["beta.tool"], got)
gate("a normal shortlist counts no failure",
     O._neural_shortlist_stats()["failures"] == 0,
     O._neural_shortlist_stats())

O._reset_neural_shortlist_stats()
_fch.get_function_call_head = lambda: _FakeHead(
    error=RuntimeError("no checkpoint"))
err = io.StringIO()
with contextlib.redirect_stderr(err):
    got = O._neural_tool_shortlist("q", _raw, "simple")
stats = O._neural_shortlist_stats()
gate("a failing shortlist returns None and is counted",
     got is None and stats["failures"] == 1, (got, stats))
gate("a failing shortlist warns instead of silently degrading",
     "WARN neural tool shortlist" in err.getvalue(), err.getvalue()[:120])

O._reset_neural_shortlist_stats()
_fch.get_function_call_head = lambda: _FakeHead([])
err = io.StringIO()
with contextlib.redirect_stderr(err):
    got = O._neural_tool_shortlist("q", _raw, "simple")
gate("an empty head ranking is a counted failure, not a silent fallback",
     got is None and O._neural_shortlist_stats()["failures"] == 1
     and "no ranking" in err.getvalue(), O._neural_shortlist_stats())
_fch.get_function_call_head = _saved_head

_saved_df = os.environ.pop("BFCL_DECODER_FUSION", None)
gate("simple keeps the top-1 shortlist", O._neural_shortlist_k("simple") == 1)
gate("multiple keeps four candidates (gold@4 98.3% vs top-1 79.3%)",
     O._neural_shortlist_k("multiple") == 4)
gate("parallel keeps candidates for several calls",
     O._neural_shortlist_k("parallel") == 6)
os.environ["BFCL_DECODER_FUSION"] = "1"
gate("decoder fusion does not change the calibrated shortlist",
     O._neural_shortlist_k("multiple") == 4
     and O._neural_shortlist_k("simple") == 1)
if _saved_df is None:
    os.environ.pop("BFCL_DECODER_FUSION", None)
else:
    os.environ["BFCL_DECODER_FUSION"] = _saved_df

# -- decoder adapter, checks and fusion -------------------------------------
add = {"name": "math.add", "description": "Add two numbers.",
       "parameters": {"type": "dict",
                      "properties": {"a": {"type": "integer"},
                                     "b": {"type": "integer"}},
                      "required": ["a", "b"]}}
dec_specs = {"math.add": (add, {"a": "a", "b": "b"}, [])}
view = O._DecoderCallView({"math.add": {"a": 2, "b": 3}}, dec_specs)
gate("the decoder adapter reads the canonical call dict",
     view.name == "math.add" and view.args == {"a": 2, "b": 3}
     and view.index is None, view)
indexed = O._DecoderCallView({"index": 0, "arguments": {"a": 2}}, dec_specs)
gate("an index token resolves to the offered name",
     indexed.name == "math.add" and indexed.args == {"a": 2}, indexed)
pair_view = O._DecoderCallView(("math.add", {"a": 1}), dec_specs)
gate("a (name, args) pair reads the same way",
     pair_view.name == "math.add" and pair_view.args == {"a": 1}, pair_view)
resolved = O._DecoderCallView({"math_add": {"a": 1}}, dec_specs)
gate("a sanitized decoder name resolves to the offered name",
     resolved.name == "math.add", resolved)
reread = O._decoder_reread("<call> math_add(a=2, b=3) </call>", dec_specs)
gate("decoder text is re-read through the name adapter",
     reread == [{"math.add": {"a": 2, "b": 3}}], reread)
gate("a re-read call with a missing required argument is dropped",
     O._decoder_reread("<call> math_add(a=2) </call>", dec_specs) == [])
gate("a re-read call with an unknown argument is dropped",
     O._decoder_reread("<call> math_add(a=2, b=3, c=4) </call>",
                       dec_specs) == [])


class _FakeDecoder:
    def __init__(self, calls=(), text=""):
        self.calls, self.text = calls, text

    def generate_with_text(self, query, specs):
        return list(self.calls), self.text


_saved_decoder = O._SCHEMA_CALL_DECODER
O._SCHEMA_CALL_DECODER = _FakeDecoder(
    text="<call> math_add(a=2, b=3) </call>")
try:
    gate("the schema decode re-reads text its own validation rejected",
         O._schema_decode("add 2 and 3", dec_specs)
         == [{"math.add": {"a": 2, "b": 3}}])
    O._SCHEMA_CALL_DECODER = _FakeDecoder()
    gate("an empty decoder answer is no calls",
         O._schema_decode("add 2 and 3", dec_specs) == [])
finally:
    O._SCHEMA_CALL_DECODER = _saved_decoder

good = O._decoder_call_checks(
    O._DecoderCallView({"math.add": {"a": 2, "b": 3}}), "add 2 and 3",
    dec_specs)
gate("a complete grounded call passes every check",
     good["ok"] and good["schema"] and good["grounding"] == 1.0, good)
missing = O._decoder_call_checks(
    O._DecoderCallView({"math.add": {"a": 2}}), "add 2", dec_specs)
gate("a schema-incomplete call is refused",
     not missing["ok"] and not missing["schema"]
     and any(r.startswith("missing_required") for r in missing["reasons"]),
     missing)
ungrounded = O._decoder_call_checks(
    O._DecoderCallView({"math.add": {"a": 2, "b": 99}}), "add 2 and 3",
    dec_specs)
gate("an ungrounded value is refused",
     not ungrounded["ok"] and ungrounded["grounding"] < 1.0
     and "ungrounded_value" in ungrounded["reasons"], ungrounded)
unknown = O._decoder_call_checks(
    O._DecoderCallView({"nope.tool": {"a": 1}}), "add 1", dec_specs)
gate("an unknown function is refused", not unknown["ok"], unknown)
low = O._decoder_call_checks(
    O._DecoderCallView({"name": "math.add", "arguments": {"a": 2, "b": 3},
                        "confidence": 0.1}), "add 2 and 3", dec_specs)
gate("a low decoder confidence is refused",
     not low["ok"] and low["confidence"] == 0.1, low)

_saved_df = os.environ.pop("BFCL_DECODER_FUSION", None)
planned = [{"math.add": {"a": 2}}]
decoded = [{"math.add": {"a": 2, "b": 3}}]
gate("decoder fusion is off by default",
     O._fuse_decoder_with_planner(planned, decoded, "add 2 and 3",
                                  dec_specs, "multiple") == planned)
gate("an unavailable decoder leaves the planner's calls untouched",
     O._fuse_decoder_with_planner(planned, [], "add 2", dec_specs,
                                  "multiple") == planned)
os.environ["BFCL_DECODER_FUSION"] = "1"
fused = O._fuse_decoder_with_planner(planned, decoded, "add 2 and 3",
                                    dec_specs, "multiple")
gate("fusion takes structure from the decoder and keeps binder values",
     fused == [{"math.add": {"a": 2, "b": 3}}], fused)
gate("simple keeps its top-1 planner call",
     O._fuse_decoder_with_planner(planned, decoded, "add 2 and 3",
                                  dec_specs, "simple") == planned)
bad = [{"math.add": {"a": 2, "b": 99}}]
gate("a decoder call that fails its checks never overrides the planner",
     O._fuse_decoder_with_planner(planned, bad, "add 2 and 3",
                                  dec_specs, "multiple") == planned)
if _saved_df is None:
    os.environ.pop("BFCL_DECODER_FUSION", None)
else:
    os.environ["BFCL_DECODER_FUSION"] = _saved_df

# -- parallel call counts ---------------------------------------------------
gate("a coordinated 'for' list states its item count",
     O._stated_parallel_count(
         "get the weather for Boston, New York, and Chicago") == 3)
gate("both states two calls",
     O._stated_parallel_count("fetch both apples and oranges") == 2)
gate("an argument list is not a call list",
     O._stated_parallel_count("add 5 and 10") == 1)
pol = O._call_count_policy("parallel", "for a, b, and c", [{"f": {}}])
gate("parallel never collapses and floors at the stated count",
     pol["collapse"] is False and pol["min_calls"] == 3, pol)
gate("simple collapses to one call",
     O._call_count_policy("simple", "x", [])["collapse"] is True)
gate("relevance is not counted",
     O._call_count_policy("irrelevance", "x", [])["max_calls"] is None)

weather_spec = {
    "get_weather": ({"name": "get_weather",
                     "parameters": {"type": "dict",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"]}},
                    {"city": "city"}, [])}
one = [{"get_weather": {"city": "Boston"}}]
expanded = O._expand_parallel_calls(
    one, "get the weather for Boston, New York, and Chicago", weather_spec)
gate("a scalar city holding the first list item expands to every item",
     [c["get_weather"]["city"] for c in expanded]
     == ["Boston", "New York", "Chicago"], expanded)
array_spec = {"f": ({"name": "f",
                     "parameters": {"type": "dict",
                                    "properties": {"xs": {"type": "array"}}}},
                    {"xs": "xs"}, [])}
arr = [{"f": {"xs": [1, 2, 3]}}]
gate("an array parameter is one call, not three",
     O._expand_parallel_calls(arr, "do 1, 2, and 3", array_spec) == arr)
two = [{"get_weather": {"city": "Boston"}},
       {"get_weather": {"city": "Chicago"}}]
gate("expansion never adds to an already-multicall turn",
     O._expand_parallel_calls(two, "for Boston and Chicago",
                              weather_spec) == two)

# -- sentence splitting ------------------------------------------------------
geom2 = _specs("rectangle.calculate_area", "circle.calculate_area")
gate("a new sentence opens its own request",
     len(O.request_clauses(
         "Calculate the area of a rectangle with length 7 and breadth 3. "
         "Find the area of a circle with radius 5.", geom2,
         sentences=True)) == 2,
     O.request_clauses(
         "Calculate the area of a rectangle with length 7 and breadth 3. "
         "Find the area of a circle with radius 5.", geom2, sentences=True))
gate("an abbreviation does not open a request",
     len(O.request_clauses(
         "Find the area of a rectangle, e.g. San Diego, with length 7.",
         geom2, sentences=True)) == 1)

# -- parallel argument-set rebuild -------------------------------------------
bmi_specs = {"calculate_bmi": (
    {"name": "calculate_bmi",
     "parameters": {"type": "dict",
                    "properties": {
                        "height": {"type": "float",
                                   "description": "The height in feet."},
                        "weight": {"type": "integer",
                                   "description": "The weight in kilograms."}},
                    "required": ["height", "weight"]}},
    {"height": "height", "weight": "weight"}, [])}
bmi_calls = [{"calculate_bmi": {"height": 6, "weight": 80}},
             {"calculate_bmi": {"height": 5.6, "weight": 80}},
             {"calculate_bmi": {"height": 60, "weight": 80}}]
rebuilt = O._rebuild_parallel_calls(
    bmi_calls,
    "Calculate the body mass index for a person who is 6 feet tall and "
    "weighs 80 kg, also for a person who is 5.6 feet and weighs 60 kg.",
    bmi_specs)
gate("the rebuild pairs figures by their unit",
     [(c["calculate_bmi"]["height"], c["calculate_bmi"]["weight"])
      for c in rebuilt] == [(6, 80), (5.6, 60)], rebuilt)

# -- optional defaults and follow-up context --------------------------------
default_specs = {"f": (
    {"name": "f",
     "parameters": {"type": "dict",
                    "properties": {
                        "x": {"type": "integer"},
                        "tol": {"type": "float",
                                "description": "Allowed error. Default 0.1"}},
                    "required": ["x"]}},
    {"x": "x", "tol": "tol"}, [])}
gate("an unstated default is dropped",
     O._drop_unstated_defaults([{"f": {"x": 1, "tol": 0.1}}], "do x 1",
                               default_specs) == [{"f": {"x": 1}}])
gate("a stated default is kept",
     O._drop_unstated_defaults([{"f": {"x": 1, "tol": 0.1}}],
                               "do x 1 with tolerance 0.1",
                               default_specs) == [{"f": {"x": 1, "tol": 0.1}}])
earlier = [{"a": {"year": 1900}}, {"a": {"year": 1950}}]
gate("a follow-up expands over earlier distinct values",
     O._continue_calls([{"b": {"year": 1950}}], earlier, "for these years",
                       {}) == [{"b": {"year": 1900}}, {"b": {"year": 1950}}])
gate("a repeated single value is not expanded",
     O._continue_calls([{"b": {"year": 3}}],
                       [{"a": {"year": 3}}, {"a": {"year": 3}}],
                       "the same duration", {}) == [{"b": {"year": 3}}])

print("BFCL-OFFICIAL-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
