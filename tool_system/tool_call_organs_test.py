#!/usr/bin/env python3
"""Gates for the tool-call organs: provenance gate, effects, schema surface,
multi-call planning and repeated-evaluation statistics.

No tool server is needed: every mechanism here is a pure decision over
already-bound data, so a fake engine is enough.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_py import call_gate as G  # noqa: E402
from core_py import call_plan as P  # noqa: E402
from core_py import effects as E  # noqa: E402
from core_py import schema_surface as S  # noqa: E402
from core_py.handle_exec_parts.create import CreateMixin  # noqa: E402
import eval_stats as ST  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        fails += 1


# -- multi-call planning ---------------------------------------------------
gate("source span keeps a trailing token",
     P.source_atoms("Play Taylor Swift and Maroon 5, with 20 minutes",
                    "Taylor Swift and Maroon")
     == ["Taylor Swift", "Maroon 5"],
     P.source_atoms("Play Taylor Swift and Maroon 5, with 20 minutes",
                    "Taylor Swift and Maroon"))
gate("paired lists zip, singletons broadcast",
     P.pair_lists({"artist": ["A", "B"], "duration": [20, 15]})
     == [{"artist": "A", "duration": 20},
         {"artist": "B", "duration": 15}])
gate("one list does not pair",
     P.pair_lists({"duration": [20]}) == [])
gate("duplicate paired rows collapse",
     len(P.pair_lists({"a": ["x", "x"], "b": [1, 1]})) == 1)
req = [{"tool": "calc", "args": {"n": 1}},
       {"tool": "calc", "args": {"n": 2}}]
gate("a missing required call is reported",
     P.missing_calls(req, [req[0]]) == [req[1]])
gate("a repeated call is required twice",
     len(P.missing_calls([req[0], req[0]], [req[0]])) == 1)
ops = [{"tool": "a", "args": {"x": 1}},
       {"tool": "b", "args": {"y": "$0"}},
       {"tool": "c", "args": {"z": 2}}]
gate("a call that reads an earlier output is deferred",
     P.dependency_levels(ops) == [0, 1, 0], P.dependency_levels(ops))
gate("independent calls fuse into one step",
     [len(g) for g in P.fusion_groups(ops)] == [2, 1],
     P.fusion_groups(ops))
guard = P.LoopGuard(max_repeats=1)
call = {"tool": "read", "args": {"id": 1}}
gate("first call passes", guard.check(call) is None)
gate("second call passes", guard.check(call) is None)
gate("third identical call stops the loop",
     guard.check(call) == "loop_detected")
guard2 = P.LoopGuard(max_calls=1)
guard2.check({"tool": "x", "args": {}})
gate("the call budget stops the loop",
     guard2.check({"tool": "y", "args": {}}) == "budget_exhausted")

# -- positional pairing of stated values ------------------------------------
gate("a run of figures is one group",
     [g["values"] for g in P.occurrence_groups(
         "Calculate the value for 10, 20 and 30 years.")]
     == [[10.0, 20.0, 30.0]],
     P.occurrence_groups("Calculate the value for 10, 20 and 30 years."))
gate("figures sharing a unit are one field's list",
     [g["values"] for g in P.occurrence_groups(
         "6 feet tall and 80 kg, also 5.6 feet and 60 kg")][:2]
     == [[6.0, 5.6], [80.0, 60.0]],
     [g["values"] for g in P.occurrence_groups(
         "6 feet tall and 80 kg, also 5.6 feet and 60 kg")])
gate("a comma list is items, a comma decimal is one value",
     [len(P.occurrence_groups(t)) for t in
      ("factorial of 5,10 and 15", "a mass of 1,5 kg")] == [1, 1]
     and [v for g in P.occurrence_groups("factorial of 5,10 and 15")
          for v in g["values"]] == [5.0, 10.0, 15.0],
     P.occurrence_groups("factorial of 5,10 and 15"))
paired = P.pair_call_sets(
    [{"bmi": {"height": 6, "weight": 80}},
     {"bmi": {"height": 5.6, "weight": 80}}],
    "Calculate the body mass index for 6 feet and 80 kg, also for 5.6 feet and 60 kg.")
gate("a repeated figure is re-paired by position",
     [c["bmi"]["weight"] for c in paired] == [80, 60], paired)
expanded = P.pair_call_sets(
    [{"pv": {"payment": 1000, "years": 30}}],
    "Pay $1000 per year at 5% for 10, 20 and 30 years.")
gate("a longer stated list expands one call",
     [c["pv"]["years"] for c in expanded] == [10, 20, 30], expanded)
shared = P.pair_call_sets(
    [{"pv": {"payment": 1000, "years": 10}},
     {"pv": {"payment": 10, "years": 20}},
     {"pv": {"payment": 20, "years": 30}}],
    "Pay $1000 per year at 5% for 10, 20 and 30 years.")
gate("the one stated shared value is broadcast",
     [c["pv"]["payment"] for c in shared] == [1000, 1000, 1000], shared)
untouched = P.pair_call_sets(
    [{"l": {"year": 2019}}, {"l": {"year": 2018}}],
    "List cases filed in 2019, also list cases filed in 2018.")
gate("single values of one field are not collapsed",
     [c["l"]["year"] for c in untouched] == [2019, 2018], untouched)
own = P.pair_call_sets(
    [{"gcd": {"num1": 96, "num2": 128}}],
    "Calculate the greatest common divisor of 96 and 128.")
gate("one call's own argument list is not read as repeats",
     own == [{"gcd": {"num1": 96, "num2": 128}}], own)
repeated = P.repeat_call(
    {"em": {"b_field": 5, "area": 2, "d_time": 4}},
    "with a change in time of 10 seconds", {})
gate("a continuation restates one field and keeps the rest",
     repeated == {"em": {"b_field": 5, "area": 2, "d_time": 10}}, repeated)
gate("a continuation with nothing attributable is not a call",
     P.repeat_call({"em": {"d_time": 4}}, "and more of the same", {}) is None)
resp = P.respectively_calls(
    "Play songs from the artists Taylor Swift and Maroon 5, with a play time "
    "of 20 minutes and 15 minutes respectively, on Spotify.",
    {"name": "spotify_play", "fields": {"artist": "value@artist",
                                       "duration": "number@duration"}},
    {"artist": "artist", "duration": "duration"}, "spotify.play")
gate("respectively pairs lists by position and keeps a digit-bearing name",
     [(c["spotify.play"]["artist"], c["spotify.play"]["duration"])
      for c in resp] == [("Taylor Swift", 20), ("Maroon 5", 15)], resp)
filled = P.numeric_order_fill(
    "Compute the Pythagorean Theorem of two side lengths: 3 and 4, 5 and 12.",
    {"fields": {"a": "number@a", "b": "number@b"},
     "parameters": {"type": "object",
                    "properties": {"a": {"type": "integer"},
                                   "b": {"type": "integer"}},
                    "required": ["a", "b"]}},
    {"a": "a", "b": "b"}, "math.pythagoras")
gate("an unbound request is filled by schema order",
     [list(c["math.pythagoras"].values()) for c in filled]
     == [[3, 4], [5, 12]], filled)

# -- pre-call gate ---------------------------------------------------------

led = G.Ledger()
led.record("city", "Paris", "user", turn=0)
gate("a user value is fresh", led.is_fresh("city", 0))
led.supersede("city", "edited:contact", turn=1)
gate("a superseded value is not fresh", not led.is_fresh("city", 1))
gate("the old value is still readable for the trace",
     led.lookup("city") is None and led.entries[0]["value"] == "Paris")
led.record("city", "Lyon", "tool_result", source_ref="geo:1", turn=2)
gate("a tool-result value is fresh again", led.is_fresh("city", 2))
led.invalidate_tool("geo", turn=3)
gate("a later use of the source tool retires its values",
     not led.is_fresh("city", 3))

spec = {"name": "weather", "fields": {"city": "value@city"},
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}
got = G.decide(spec, {"city": "Paris"}, led)
gate("all required bound -> execute",
     got["outcome"] == "execute" and got["reason"] == "all_required_bound",
     got)
got = G.decide(spec, {}, G.Ledger(), text="weather in Paris")
gate("a missing user value -> ask with one question",
     got["outcome"] == "ask" and "city" in got["question"], got)
led2 = G.Ledger()
led2.record("city", "Paris", "user", turn=0)
led2.supersede("city", "edited", turn=1)
got = G.decide(spec, {}, led2)
gate("a stale value -> retrieve, not reuse",
     got["outcome"] == "retrieve" and got["reason"] == "stale_value", got)
other = {"function": {"name": "geo_lookup",
                      "parameters": {"properties": {"city": {"type": "string"}}}}}
got = G.decide(spec, {}, G.Ledger(), registry=[other])
gate("a value another tool can return -> retrieve",
     got["outcome"] == "retrieve" and got["suppliers"] == ["geo_lookup"], got)
d_spec = {"name": "delete_contact", "fields": {"who": "person@who"},
          "parameters": {"type": "object",
                         "properties": {"who": {"type": "string"}},
                         "required": ["who"]}}
got = G.decide(d_spec, {}, G.Ledger())
gate("a destructive call with no value declines",
     got["outcome"] == "decline" and got["reason"] == "no_tool_fits", got)
led3 = G.Ledger()
got = G.apply(spec, {"city": "Paris"}, led3)
gate("an executed call records its provenance",
     got["outcome"] == "execute" and led3.current("city")["source_kind"] == "user")

# -- effect knowledge ------------------------------------------------------
e = E.effect_of({"name": "delete_contact", "fields": {"who": "person@who"}},
                "create")
gate("a destructive name is destructive whatever the action",
     e["destructive"] and e["effect"] == "destructive", e)
e = E.effect_of({"name": "find_weather", "fields": {"city": "value@city"}},
                "create")
gate("a reader-shaped call is a write only by its action",
     e["write"] and not e["destructive"], e)
gate("a query action is a read", E.effect_of({"name": "notes"}, "query")["read"])
gate("the effect line is compact and declared",
     E.effect_line({"name": "add_note", "fields": {"title": "keyword"}})
     == "effect=write,non-idempotent footprint=+title",
     E.effect_line({"name": "add_note", "fields": {"title": "keyword"}}))
bad, why = E.footprint_violation({"fields": {"title": "keyword"}},
                                {"title": "x", "secret": "y"})
gate("an undeclared argument is a footprint violation",
     bad == ["secret"] and "secret" in why, (bad, why))
gate("internal keys are not arguments",
     E.footprint_violation({"fields": {"title": "keyword"}},
                           {"title": "x", "_persons": ["a"]}) == ([], ""))
gate("a schema-less tool cannot violate its footprint",
     E.footprint_violation({}, {"anything": 1}) == ([], ""))
gate("a destructive call is safe when the request asked for it",
     E.refusal_safe({"name": "delete_contact"}, "delete contact Ana"))
gate("a destructive call is refused when the request did not",
     not E.refusal_safe({"name": "delete_contact"}, "show me Ana"))

# -- schema surface --------------------------------------------------------
fn = {"name": "spotify_play",
      "description": "Play songs.",
      "parameters": {"type": "object",
                     "properties": {"artist": {"type": "string"},
                                    "duration": {"type": "integer"},
                                    "tags": {"type": "array",
                                             "items": {"type": "string"}}},
                     "required": ["artist", "duration"]}}
line = S.compile_schema(fn)
gate("the compiled schema is one line with required markers",
     line.startswith("spotify_play [") and "artist:string*" in line
     and "tags:array<string>" in line and "{" not in line, line)
gate("a description is dropped unless asked for",
     "Play songs." not in line
     and "Play songs." in S.compile_schema(fn, description_chars=40))
aliases = S.alias_candidates("spotify_play")
gate("aliases include separator and plural forms",
     "spotify play" in aliases and "spotify_plays" in aliases, aliases)
gate("an alias map resolves a spoken name",
     S.resolve("spotify play", S.alias_map([fn])) == "spotify_play")
both = [{"name": "get_weather"}, {"name": "weather_get"}]
gate("a colliding alias is dropped, never guessed",
     "get weather" in S.alias_map(both)
     and "weather get" in S.alias_map(both)
     and S.resolve("weather", S.alias_map(both)) == "weather")
gate("a bounded registry description stops at the limit",
     len(S.describe_registry([fn, {"name": "b"}, {"name": "c"}],
                             limit=2).splitlines()) == 2)

# -- respectively pairing in the create path -------------------------------
class Fake:
    _MULTI_CREATE_CAP = 8
    _multi_depth = 0

    def __init__(self, rounds):
        self.rounds = list(rounds)

    def extract(self, text, tool):
        return self.rounds.pop(0) if self.rounds else {}

    def _run_many(self, pieces, reads, tool, t, since):
        return {"parts": reads, "pieces": pieces}


t = {"fields": {"artist": "value@artist", "duration": "number@duration"},
     "field_meta": {}, "multi_call": True}
class PairFake(Fake):
    """Extraction over the masked text, the way the real binder behaves."""
    def extract(self, text, tool):
        out = {}
        if "Taylor" in text:
            out["artist"] = "Taylor Swift and Maroon"
        for n in (20, 15):
            if str(n) in text:
                out["duration"] = n
                break
        return out


fake = PairFake([])
rows = CreateMixin._respectively_rows(
    fake, "Play Taylor Swift and Maroon 5, with 20 and 15 minutes "
    "respectively, on Spotify", "t", t, {"artist": "Taylor Swift and Maroon",
                                        "duration": 20}, None)
gate("respectively pairs the lists into two calls",
     rows is not None and len(rows["parts"]) == 2
     and rows["parts"][1]["duration"] == 15, rows)
gate("a request without respectively is left alone",
     CreateMixin._respectively_rows(Fake([{}]), "5 and 10", "t", t, {}, None)
     is None)

# -- argument-set enumeration ---------------------------------------------
reads = [n for _p, n in P.numeric_readings("$400,000 and 12,50")]
gate("grouped thousands read as one number", 400000.0 in reads, reads)
gate("a comma figure keeps both readings",
     12.5 in reads and 12.0 in reads, reads)
gate("every spelling of a number is masked",
     P.mask_values("$400,000 then 400000", [400000]).strip() == "then",
     P.mask_values("$400,000 then 400000", [400000]))
gate("a value is stated by value, not by spelling",
     P.value_stated(400000, "cost $400,000")
     and P.value_stated(5, "5,10 and 15"))
gate("anchor words come from name and description",
     {"radius"} <= P.anchor_words("radius", "The radius in meters"))
gate("the nearest anchor owns a value",
     P.attribute_value(20, "height 6 and weight 20",
                       {"height": {"height"}, "weight": {"weight"}})
     == "weight")
gate("a tie attributes to nobody",
     P.attribute_value(2, "a 2 b", {"a": {"a"}, "b": {"b"}}) is None)
gate("values are collected in stated order",
     P.argument_lists(Fake([{"n": 10}, {"n": 15}, {}]).extract,
                      "n of 5, 10 and 15", "t", {"n": 5},
                      {"n": "number@n"}) == {"n": [5, 10, 15]},
     P.argument_lists(Fake([{"n": 10}, {"n": 15}, {}]).extract,
                      "n of 5, 10 and 15", "t", {"n": 5},
                      {"n": "number@n"}))
gate("lists pair into calls with singleton broadcast",
     P.pair_lists({"a": [1, 2], "b": [10, 20], "c": ["x"]})
     == [{"a": 1, "b": 10, "c": "x"}, {"a": 2, "b": 20, "c": "x"}])

# -- repeated-evaluation statistics ---------------------------------------
ci = ST.mean_ci([0.2, 0.3, 0.25])
gate("the interval brackets the mean",
     ci["lo"] < ci["mean"] < ci["hi"] and ci["n"] == 3, ci)
gate("one run has no fake interval",
     ST.mean_ci([0.2])["lo"] == ST.mean_ci([0.2])["hi"] == 0.2)
gate("the detectable effect shrinks with repeats",
     ST.mde(0.2, 20, 3) < ST.mde(0.2, 20, 1))
base = [{"sections": {"overall": 0.10}, "categories": {}},
        {"sections": {"overall": 0.12}, "categories": {}}]
after = [{"sections": {"overall": 0.11}, "categories": {}},
         {"sections": {"overall": 0.13}, "categories": {}}]
row = ST.compare(base, after)[0]
gate("a small repeated delta is marked noise",
     row["metric"] == "overall" and row["verdict"] == "noise", row)

print("TOOL-CALL-ORGANS-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)

# -- registry-bounded shortlist -------------------------------------------
reg = [{"name": "get_weather", "description": "forecast for a city"},
       {"name": "send_email", "description": "mail a message"},
       {"name": "book_hotel", "description": "reserve a room"}]
sl = S.bounded_shortlist("what is the weather in Paris", reg, k=2)
gate("the shortlist is bounded and ranked",
     sl["decision"] == "ok" and sl["candidates"][0] == "get_weather"
     and len(sl["candidates"]) <= 2, sl)
sl = S.bounded_shortlist("zzz qqq", reg, k=2)
gate("no shared evidence means no_tool_fits, not the whole registry",
     sl["decision"] == "no_tool_fits" and sl["candidates"] == [], sl)
sl = S.bounded_shortlist("weather", reg, k=1, expand_to=3, floor=0.99)
gate("a weak top match expands the depth once",
     sl["depth"] == 1 or sl["depth"] == 3, sl)
many = [{"name": "tool_%d" % i} for i in range(50)]
sl = S.bounded_shortlist("tool 7", many, k=5)
gate("the hard cap holds on a large registry", len(sl["candidates"]) <= 5, sl)
