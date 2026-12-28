"""Registry-bounded shortlist: field evidence, domain context, Rust parity.

The shortlist is a bound, not a sweep: it must rank a large live catalogue by
what the request says about a tool (name, description, argument names and
descriptions, enum values, examples), let the offered catalogue itself decide
which tokens are distinctive, and stay deterministic.  The scoring loop has a
Rust kernel (organ-rs/src/shortlist.rs) with a Python parity fallback.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from core_py import schema_surface as S  # noqa: E402
from organ.function_call_head import SchemaFunctionCallHead  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def fn(name, description="", properties=None, required=None, examples=None):
    params = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required
    if examples:
        params["examples"] = examples
    return {"name": name, "description": description, "parameters": params}


def top(text, specs, **kw):
    got = S.bounded_shortlist(text, specs, **kw)
    return got, (got["candidates"][0] if got["candidates"] else None)


# -- name evidence stays the strongest ------------------------------------
reg = [fn("get_weather", "forecast for a city"),
       fn("send_email", "mail a message"),
       fn("book_hotel", "reserve a room")]
got, best = top("what is the weather in Paris", reg, k=2)
gate("a name word ranks its tool first", best == "get_weather", got)

# -- parameter names and descriptions are evidence -----------------------
reg = [fn("locate", "find a point", {"latitude": {"type": "number"},
                                    "longitude": {"type": "number"}}),
       fn("translate", "convert text", {"text": {"type": "string"},
                                       "language": {"type": "string"}})]
got, best = top("what latitude is the point at", reg, k=2)
gate("an argument name ranks its tool", best == "locate", got)

reg = [fn("convert", "change units", {"value": {"type": "number"},
                                      "unit": {"type": "string",
                                               "description": "target currency"}}),
       fn("summarize", "shorten text", {"text": {"type": "string"},
                                        "words": {"type": "integer"}})]
got, best = top("convert 5 to the target currency", reg, k=2)
gate("an argument description ranks its tool", best == "convert", got)

# -- enum values and examples are evidence -------------------------------
reg = [fn("set_mode", "choose a mode", {"mode": {"type": "string",
                                                "enum": ["eco", "turbo"]}}),
       fn("set_volume", "choose a level", {"level": {"type": "integer"}})]
got, best = top("switch to turbo", reg, k=2)
gate("an enum value ranks its tool", best == "set_mode", got)

reg = [fn("order_drink", "order something", {"drink": {"type": "string",
                                                      "examples": ["espresso"]}}),
       fn("order_food", "order something", {"food": {"type": "string"}})]
got, best = top("an espresso please", reg, k=2)
gate("an example value ranks its tool", best == "order_drink", got)

# -- domain context: a token every tool carries is worth less ------------
unique = [{"name": "alpha common"}, {"name": "beta common"}]
shared = [{"name": "alpha common"}, {"name": "alpha common two"}]


def alpha_score(specs):
    fields, covers, phrases, q_ids = S._shortlist_arrays(
        [(s["name"], s) for s in specs], "alpha common")
    return S._python_shortlist_scores(fields, covers, phrases, q_ids)[0]


gate("a token shared by the catalogue weighs less than a unique one",
     alpha_score(unique) > alpha_score(shared),
     (alpha_score(unique), alpha_score(shared)))

# -- the phrase bonus needs the whole name said in order -----------------
reg = [fn("book_hotel", "reserve a room", {"city": {"type": "string"}})]
got_a, _ = top("book hotel in Rome", reg)
got_b, _ = top("book a room in Rome", reg)
gate("a contiguous name phrase scores higher",
     got_a["scores"]["book_hotel"] > got_b["scores"]["book_hotel"],
     (got_a["scores"], got_b["scores"]))

# -- bounded, deterministic, and honest about a weak catalogue ----------
many = [fn("tool_%d" % i, "operation %d" % i) for i in range(200)]
got = S.bounded_shortlist("run tool 42", many, k=5)
gate("a large catalogue stays bounded", len(got["candidates"]) <= 5, got)
gate("a named tool wins inside a large catalogue",
     got["candidates"] and got["candidates"][0] == "tool_42", got)
gate("repeated ranking is identical",
     S.bounded_shortlist("run tool 42", many, k=5) == got)

flat = [fn("get_thing_%d" % i, "get a thing") for i in range(30)]
got = S.bounded_shortlist("get", flat, k=5)
gate("a token every tool shares does not fake a winner",
     got["decision"] == "ambiguous", got)

got = S.bounded_shortlist("zzz qqq", reg, k=3)
gate("no shared evidence means no_tool_fits",
     got["decision"] == "no_tool_fits" and got["candidates"] == [], got)

# -- identifiers split into words, and plurals fold ----------------------
reg = [fn("getWeather", "weather forecast"),
       fn("sendEmail", "mail a message")]
got, best = top("get the weather", reg, k=2)
gate("camelCase tool names match the request's words",
     best == "getWeather", got)

reg = [fn("list_cities", "", {"cityNames": {"type": "array"}}),
       fn("list_users", "", {"userIds": {"type": "array"}})]
got, best = top("which city names are known", reg, k=2)
gate("camelCase argument names are evidence", best == "list_cities", got)

reg = [fn("resolve_place", "resolve a location",
          {"cityName": {"type": "string"}}),
       fn("resolve_person", "resolve a person",
          {"personName": {"type": "string"}})]
got, best = top("resolve the cities I mention", reg, k=2)
gate("a plural request matches a singular schema word",
     best == "resolve_place", got)
gate("the exact token survives next to its fold",
     S.match_tokens("cities") == ["cities", "city"], S.match_tokens("cities"))

# -- exact one-letter identifiers remain evidence -------------------------
for name in ("x", "q"):
    got, best = top(name, [fn(name)], k=1)
    gate("an exact one-letter tool name selects its tool: " + name,
         best == name and got["decision"] == "ok", got)
gate("one-letter grammar words remain stopwords",
     S._canonical_tokens("a i") == [], S._canonical_tokens("a i"))

# -- every declared retrieval trigger survives canonicalization -----------
intent_reg = [fn("search_notes"), fn("random_notes", "project guidance")]
for trigger in "search look seek locate retrieve fetch discover".split():
    got, best = top(trigger + " guidance about a project", intent_reg, k=1)
    gate("retrieval intent expands for literal: " + trigger,
         best == "search_notes", got)

# -- generic search tools receive the open-domain knowledge prior ---------
for name in ("search", "knowledge.search"):
    got, best = top("what is the Imjin war",
                    [fn(name), fn("weather.current")], k=2)
    gate("knowledge prior reaches a bare search schema: " + name,
         best == name, got)

weather_only = fn("weather.current",
                  "Fetches current weather information for a location.")
got = S.bounded_shortlist("what is the Imjin war", [weather_only], k=1)
gate("knowledge prior does not promote an unrelated domain tool",
     got["decision"] == "no_tool_fits" and got["candidates"] == []
     and got["score_list"] == [0.0], got)

# -- non-ASCII names still provide their own strongest evidence ------------
cjk_reg = [fn("天气查询"), fn("other", "天气")]
got, best = top("天气", cjk_reg, k=1)
gate("a CJK tool name outranks a description-only match",
     best == "天气查询" and got["score_list"][0] > got["score_list"][1], got)

# -- lexical fallback scores stay aligned with input documents ------------
head = SchemaFunctionCallHead()


def unavailable(_query):
    raise RuntimeError("test: neural backend unavailable")


head.embed_query = unavailable
duplicate_specs = {
    "a.same": fn("same_tool", "alpha beta"),
    "b.same": fn("same_tool", "gamma delta"),
}
ranked = head.rank("gamma delta", duplicate_specs)
gate("missing-backend ranking does not collapse duplicate names",
     ranked[0][0] == "b.same" and ranked[0][1] > ranked[1][1], ranked)

unnamed_specs = {
    "a.unnamed": {"description": "alpha beta"},
    "b.named": fn("named_tool", "gamma delta"),
}
aligned = {key: score for score, key in SchemaFunctionCallHead._lexical_ranking(
    "gamma delta", unnamed_specs)}
gate("lexical fallback keeps skipped unnamed documents at zero",
     aligned["a.unnamed"] == 0.0 and aligned["b.named"] > 0.0, aligned)

# -- Rust kernel and Python fallback agree --------------------------------
cases = [
    ("what is the weather in Paris", reg),
    ("x", [fn("x")]),
    ("locate guidance about a project", intent_reg),
    ("天气", cjk_reg),
    ("book hotel in Rome", [fn("book_hotel", "reserve a room",
                               {"city": {"type": "string"}})]),
    ("switch to turbo", [fn("set_mode", "choose a mode",
                            {"mode": {"type": "string",
                                      "enum": ["eco", "turbo"]}})]),
    ("run tool 42", many),
    ("get", flat),
]
worst = 0.0
for text, specs in cases:
    items = [(s["name"], s) for s in specs]
    fields, covers, phrases, q_ids = S._shortlist_arrays(items, text)
    py = S._python_shortlist_scores(fields, covers, phrases, q_ids)
    rs = S._rust_shortlist_scores(fields, covers, phrases, q_ids)
    if rs is None:
        gate("Rust kernel present for parity (%s)" % text[:20], False,
             "librebar_organ.so not loadable")
        continue
    worst = max(worst, max(abs(a - b) for a, b in zip(py, rs)))
gate("Rust and Python scores agree", worst < 1e-4, "max delta %.3g" % worst)

print("SCHEMA-SHORTLIST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
