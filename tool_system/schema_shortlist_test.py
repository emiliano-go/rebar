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

# -- Rust kernel and Python fallback agree --------------------------------
cases = [
    ("what is the weather in Paris", reg),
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
