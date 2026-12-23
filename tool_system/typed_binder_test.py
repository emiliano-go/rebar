"""Typed candidate-span binder: type-filtered binding with abstention.

The binder is opt-in (REBAR_TYPED_BINDER). These gates pin the rules that
matter when it is on: a field takes only a span of an accepted kind and base
type, optional fields need stronger evidence (or their own anchor nearby), an
ambiguous tie is refused, and a refusal is recorded rather than silently
turning into an invented argument.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from core_py.call_plan import bind_candidates  # noqa: E402
from core_py.extraction_bind import (  # noqa: E402
    TYPED_BINDER_ENV, _value_fits_base, bind_typed, typed_binder_on,
    typed_candidates, numeric_value)
from core_py.extraction_parts.anchor import AnchorMixin  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def cand(kind, value, start, end, score):
    return {"kind": kind, "value": value, "start": start, "end": end,
            "score": score}


# -- the flag ----------------------------------------------------------------
saved = os.environ.pop(TYPED_BINDER_ENV, None)
gate("the typed binder is off by default", typed_binder_on() is False)
os.environ[TYPED_BINDER_ENV] = "1"
gate("the typed binder opts in", typed_binder_on() is True)
os.environ[TYPED_BINDER_ENV] = "0"
gate("an explicit 0 keeps the legacy pass", typed_binder_on() is False)
if saved is None:
    os.environ.pop(TYPED_BINDER_ENV, None)
else:
    os.environ[TYPED_BINDER_ENV] = saved

# -- base-type compatibility -------------------------------------------------
gate("a number field refuses a name",
     not _value_fits_base("Paris", "number"))
gate("a number field takes a figure", _value_fits_base(4, "number"))
gate("a boolean field refuses a figure",
     not _value_fits_base(4, "boolean"))
gate("a boolean field takes yes", _value_fits_base("yes", "boolean"))
gate("an enum field holds only declared values",
     _value_fits_base("all", "value", {"enum": ["all", "one"]})
     and not _value_fits_base("some", "value", {"enum": ["all", "one"]}))

# -- bind_candidates: thresholds, ties, span reuse ---------------------------
two_titles = [cand("title", "Alpha", 0, 5, 1.0),
              cand("title", "Beta", 10, 14, 1.0)]
r = bind_candidates(two_titles, ["title"], {"title": ["title"]},
                    required=["title"])
gate("a tie between equal spans abstains",
     not r["bindings"] and r["abstained"][0]["reason"] == "ambiguous_span", r)

one = [cand("title", "Alpha", 0, 5, 1.0)]
r = bind_candidates(one, ["note"], {"note": ["title"]})
gate("an optional field refuses a single weak hit",
     not r["bindings"] and r["abstained"][0]["reason"] == "low_confidence", r)
r = bind_candidates(one, ["note"], {"note": ["title"]},
                    anchor_ok=lambda f, c: True)
gate("the field's own anchor lowers the optional bar",
     r["bindings"].get("note", {}).get("value") == "Alpha", r)
r = bind_candidates(one, ["title"], {"title": ["title"]}, required=["title"])
gate("a required field takes one hit",
     r["bindings"].get("title", {}).get("value") == "Alpha", r)
r = bind_candidates(one, ["a", "b"], {"a": ["title"], "b": ["title"]},
                    required=["a", "b"])
gate("one span is bound once",
     "a" in r["bindings"] and "b" not in r["bindings"]
     and r["abstained"][0]["reason"] in ("span_already_bound",
                                        "no_typed_candidate"), r)
r = bind_candidates([], ["title"], {"title": ["title"]}, required=["title"])
gate("no candidate is an abstention, not a value",
     not r["bindings"] and r["abstained"][0]["reason"] == "no_typed_candidate",
     r)

# -- typed_candidates: real readers, typed kinds -----------------------------
cands = typed_candidates("book a table for four at City Tavern")
kinds = {c["kind"] for c in cands}
gate("the party size is a typed number candidate",
     any(c["kind"] == "party_num" and c["value"] == 4 for c in cands), kinds)
gate("the venue is a typed candidate",
     any(c["kind"] == "venue" and c["value"] == "City Tavern"
         for c in cands), kinds)
gate("every candidate carries a span",
     all(isinstance(c["start"], int) and c["end"] >= c["start"]
         for c in cands))

# -- bind_typed: wiring, type filter, abstention -----------------------------
class _Engine:
    """Only the anchor helper the binder needs."""

    def _anchor_matches(self, anchor, text):
        parts = [p for p in re.split(r"[_ ]+", anchor.lower()) if p]
        if not parts:
            return []
        pat = r"\b" + r"[_ ]+".join(re.escape(p) for p in parts) + r"\b"
        return [(m.start(), m.end()) for m in re.finditer(pat, text, re.I)]

    _anchor_evidence = AnchorMixin._anchor_evidence


t = {"verbs": {"create": ["book"]},
     "fields": {"party_size": "number@party size",
                "venue": "value@venue",
                "rating": "number@rating"},
     "field_meta": {},
     "parameters": {"required": ["party_size"]}}
out = {}
bind_typed(_Engine(), t, out, "book a table for four at City Tavern")
gate("a required number binds its typed span", out.get("party_size") == 4, out)
gate("a compatible optional span binds", out.get("venue") == "City Tavern",
     out)
gate("a field with weak or no evidence abstains",
     "rating" not in out and any(a["field"] == "rating"
                                and a["reason"] in ("no_typed_candidate",
                                                    "low_confidence")
                                for a in out.get("_bind_abstained") or ()),
     out.get("_bind_abstained"))

# a weak optional hit without its anchor is refused; with the anchor it binds
t2 = {"verbs": {"create": ["find"]},
      "fields": {"sort": "value@sort"},
      "field_meta": {}, "parameters": {}}
out = {}
bind_typed(_Engine(), t2, out, "find the best bistro")
gate("a weak optional span without its anchor abstains",
     "sort" not in out and any(a["field"] == "sort"
                              and a["reason"] == "low_confidence"
                              for a in out.get("_bind_abstained") or ()), out)
out = {}
bind_typed(_Engine(), t2, out, "find the best bistro, sort by quality")
gate("the anchor beside the span lets the optional field bind",
     out.get("sort") == "best", out)

# a value of the wrong base type is never bound, even with an accepted kind
t3 = {"verbs": {"create": ["add"]},
      "fields": {"year": "number@year"},
      "field_meta": {}, "parameters": {"required": ["year"]}}
out = {}
bind_typed(_Engine(), t3, out, "add the song Alpha")
gate("a title span is not bound to a number field", "year" not in out, out)

# -- candidate readers: the sentence's own typed spans ----------------------
def values(text, kind):
    return [c["value"] for c in typed_candidates(text) if c["kind"] == kind]

gate("a backticked name is a code span",
     "mapArea" in values("element `mapArea` here", "code"),
     values("element `mapArea` here", "code"))
gate("an unquoted identifier is a code span",
     "initialStateObject" in values("pass initialStateObject now", "code"),
     values("pass initialStateObject now", "code"))
gate("a SQL argument keeps its inner quotes",
     "SELECT * FROM t WHERE s = 'active'"
     in values("run 'SELECT * FROM t WHERE s = 'active'' please", "code"),
     values("run 'SELECT * FROM t WHERE s = 'active'' please", "code"))
gate("a key=value pair carries its key",
     any(c["value"] == "Paris" and c.get("key") == "city"
         for c in typed_candidates("city=Paris") if c["kind"] == "kv"))
gate("a from/to range yields both ends",
     "Boston" in values("from Boston to New York", "range_from")
     and "New York" in values("from Boston to New York", "range_to"),
     values("from Boston to New York", "range_from"))
gate("an enumeration is one list candidate",
     ["completed", "failed"] in values(
         "status is 'completed' or 'failed'", "list"),
     values("status is 'completed' or 'failed'", "list"))
gate("a clock time is a 24-hour number",
     23 in values("opens until 11 PM", "number"),
     values("opens until 11 PM", "number"))
gate("a number with a unit yields both spans",
     5 in values("radius 5 ft", "number") and "ft" in values("radius 5 ft", "unit"))

# -- bind_typed: generic accept, anchors, enums, overrides -------------------
class _Engine2(_Engine):
    pass


t4 = {"verbs": {"create": ["find"]},
      "fields": {"parent": "value@parent"},
      "field_meta": {}, "parameters": {}}
out = {}
bind_typed(_Engine2(), t4, out, "the composite `mapArea` element")
gate("a field with no semantic tags takes a code span",
     out.get("parent") == "mapArea", out)

t5 = {"verbs": {"create": ["find"]},
      "fields": {"controller": "value@controller",
                 "parent": "value@parent"},
      "field_meta": {}, "parameters": {}}
out = {}
bind_typed(_Engine2(), t5, out,
           "the `mapController` result set controller, the `mapArea` UI element")
gate("the anchor beside one of two code spans breaks the tie",
     out.get("controller") == "mapController", out)
gate("the span left over binds the other field",
     out.get("parent") == "mapArea", out)

t6 = {"verbs": {"create": ["set"]},
      "fields": {"mode": "value@mode"},
      "field_meta": {"mode": {"enum": ["fast", "safe"]}}, "parameters": {}}
out = {}
bind_typed(_Engine2(), t6, out, "please use safe mode")
gate("a declared enum member stated in the sentence binds",
     out.get("mode") == "safe", out)

t7 = {"verbs": {"create": ["use"]},
      "fields": {"target": "value@target"},
      "field_meta": {}, "parameters": {}}
out = {"target": "the wrong phrase"}
bind_typed(_Engine2(), t7, out, "use `XyzMode.XYZ` for storage")
gate("a backticked span corrects an earlier guess",
     out.get("target") == "XyzMode.XYZ" and out.get("_bind_overrides"), out)
out = {"target": "XyzMode.XYZ"}
bind_typed(_Engine2(), t7, out, "use `XyzMode.XYZ` for storage")
gate("a value already read from a code span is not flipped",
     out.get("target") == "XyzMode.XYZ" and not out.get("_bind_overrides"), out)

t8 = {"verbs": {"create": ["count"]},
      "fields": {"party_size": "number@party size"},
      "field_meta": {}, "parameters": {"required": ["party_size"]}}
out = {}
bind_typed(_Engine2(), t8, out, "book a table for four people")
gate("a required number binds a word number",
     out.get("party_size") == 4, out)

# -- numeric strings with units (BFCL simple_10: "6cm and 10cm") ------------
gate("a number field takes a figure with a unit",
     _value_fits_base("10cm", "number"))
gate("a numeric unit string coerces to its number",
     numeric_value("10cm") == 10 and numeric_value("2.5 kg") == 2.5)
gate("a non-numeric string is not a number",
     numeric_value("3x^2") is None and numeric_value("Paris") is None)
t9 = {"verbs": {"create": ["set"]},
      "fields": {"radius": "number@radius"},
      "field_meta": {},
      "parameters": {"type": "dict",
                     "properties": {"radius": {"type": "integer"}},
                     "required": ["radius"]}}
out = {}
bind_typed(_Engine2(), t9, out, "set radius=10cm")
gate("a bound numeric string loses its unit", out.get("radius") == 10, out)

# the real BFCL simple_10 request: two lengths with units, two int fields
t10 = {"verbs": {"create": ["calculate"]},
       "fields": {"base": "number@base", "height": "number@height",
                  "unit": "value@unit"},
       "field_meta": {},
       "parameters": {"type": "dict",
                      "properties": {"base": {"type": "integer"},
                                     "height": {"type": "integer"},
                                     "unit": {"type": "string"}},
                      "required": ["base", "height"]}}
out = {}
bind_typed(_Engine2(), t10, out,
           "Calculate the area of a right-angled triangle given the "
           "lengths of its base and height as 6cm and 10cm.")
gate("BFCL simple_10 binds both unit-bearing lengths",
     out.get("base") == 6 and out.get("height") == 10, out)

# -- city/state spans stay whole (BFCL simple_85 / multiple_62) ------------
cands = typed_candidates(
    "What's the approximate distance between Boston, MA, and "
    "Washington, D.C. in mile?")
places = [c["value"] for c in cands if c["kind"] == "place"]
gate("the full city/state span is kept",
     "Boston, MA" in places and "Washington, D.C." in places, places)
gate("the city is not the state",
     "Boston" in [c["value"] for c in cands if c["kind"] == "place_city"],
     [c["value"] for c in cands if c["kind"] == "place_city"])
gate("the state is its own typed span",
     "MA" in [c["value"] for c in cands if c["kind"] == "place_state"],
     [c["value"] for c in cands if c["kind"] == "place_state"])
multi = [c["value"] for c in typed_candidates("in Olvey New Hampshire")
         if c["kind"] == "place_state"]
gate("a two-word state is one state", "New Hampshire" in multi, multi)

# -- an optional parameter is not invented (BFCL simple_41) ----------------
perm = {"verbs": {"create": ["calculate"]},
        "fields": {"medium_permittivity":
                   "number@medium_permittivity"},
        "field_meta": {},
        "parameters": {"type": "dict",
                       "properties": {"medium_permittivity":
                                      {"type": "float"}},
                       "required": []}}
out = {}
bind_typed(_Engine2(), perm, out,
           "Calculate the electromagnetic force between two charges of "
           "5C and 7C placed 3 meters apart.")
gate("a bare figure does not bind an unnamed optional parameter",
     "medium_permittivity" not in out, out)
out = {}
bind_typed(_Engine2(), perm, out, "use a medium permittivity of 5")
gate("a named optional parameter still binds",
     out.get("medium_permittivity") == 5, out)

print("TYPED-BINDER-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)

# -- reconciled values in the real pipeline (BFCL live/simple buckets) ------
def reconcile(name, fields, params, out, text, want):
    t = {"verbs": {"create": ["use"]}, "fields": fields, "field_meta": {},
         "parameters": params}
    got = dict(out)
    bind_typed(_Engine2(), t, got, text)
    gate(name, all(got.get(k) == v for k, v in want.items()), got)

reconcile("a figure with the field's unit wins over a bare one",
          {"time": "number@time"},
          {"type": "object", "properties": {"time": {"type": "integer"}},
           "required": ["time"]},
          {"time": 2020},
          "wait up to 600 seconds for the ride",
          {"time": 600})
reconcile("swapped figures are put back by their units",
          {"frequency": "number@frequency", "duration": "number@duration"},
          {"type": "object", "properties": {"frequency": {"type": "number"},
                                           "duration": {"type": "number"}},
           "required": ["frequency", "duration"]},
          {"frequency": 5, "duration": 440},
          "generate a sound of 440Hz frequency for 5 seconds",
          {"frequency": 440, "duration": 5})
reconcile("a 95% confidence level is the fraction 0.95",
          {"confidence_level": "number@confidence_level"},
          {"type": "object",
           "properties": {"confidence_level": {"type": "number"}},
           "required": ["confidence_level"]},
          {"confidence_level": 0.9},
          "give a 95% confidence interval",
          {"confidence_level": 0.95})
reconcile("an identifier enumeration fills a string argument",
          {"repos": "value@repos"},
          {"type": "object", "properties": {"repos": {"type": "string"}},
           "required": ["repos"]},
          {},
          "history of org/one and org-two/two",
          {"repos": "org/one,org-two/two"})
reconcile("a length argument keeps the sentence's order",
          {"base": "number@base", "height": "number@height"},
          {"type": "object", "properties": {"base": {"type": "integer"},
                                           "height": {"type": "integer"}},
           "required": ["base", "height"]},
          {"base": 6, "height": 10},
          "base and height as 6cm and 10cm",
          {"base": 6, "height": 10})
