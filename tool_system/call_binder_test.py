"""Argument-binding organ: span readers, affinity and reconciliation.

The organ is deterministic, so each gate pins one rule the BFCL failure
buckets depended on: a city is not a unit word, a percentage for a fraction
field is 0.95 not 0.9, two swapped figures are put back in their own
arguments, and a value that already contains the candidate is not downgraded.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from organ.call_binder import (  # noqa: E402
    EXTRA_READERS, address_spans, affinity, bind_fields, comma_place_spans,
    field_family, format_spans, joined_enumeration_spans, literal_spans,
    money_spans, month_spans, normalize_value, percent_spans, unit_family,
)

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def values(reader, text, kind=None):
    return [s[1] for s in reader(text) if kind is None or s[0] == kind]


def cand(kind, value, start, end, score, **extra):
    c = {"kind": kind, "value": value, "start": start, "end": end,
         "score": score}
    c.update(extra)
    return c


# -- unit lexicons ----------------------------------------------------------
gate("seconds are a time unit", unit_family("seconds") == "time")
gate("Hz is a frequency unit", unit_family("Hz") == "frequency")
gate("Tesla is a magnetic unit", unit_family("Tesla") == "magnetic")
gate("a street name is not a unit", unit_family("Addison") is None)
gate("a frequency field asks for a frequency",
     field_family("resonant_frequency") == "frequency")
gate("a duration field asks for time",
     field_family("duration") == "time")

# -- span readers -----------------------------------------------------------
addr = values(address_spans, "ride from 2020 Addison Street, Berkeley, CA, "
                             "USA, and I can wait 600 seconds")
gate("a full street address is one span",
     addr and addr[0] == "2020 Addison Street, Berkeley, CA, USA", addr)
places = values(comma_place_spans,
                "at Riga, Latvia, and London, UK in December")
gate("a city with a foreign region is a place",
     "Riga, Latvia" in places and "London, UK" in places, places)
gate("a date is not a comma place",
     not any("December" in p for p in places), places)
gate("a month is its own span", "December" in values(month_spans,
                                                    "in December and January"))
lits = values(literal_spans,
              "scores {'math':90, 'science':75} and point [46.6, 1.88]")
gate("a dict literal is one structured span",
     {"math": 90, "science": 75} in lits, lits)
gate("a bracketed list is one structured span",
     [46.6, 1.88] in lits, lits)
gate("a percentage also states its fraction",
     0.95 in values(percent_spans, "a 95% interval"))
gate("money with a magnitude suffix is scaled",
     1200000 in values(money_spans, "revenue of $1.2M"))
gate("a stated loss is negative money",
     -1000 in values(money_spans, "a loss of $1000"))
gate("an output format is a typed span",
     "dictionary" in values(format_spans,
                            "return them in the form of dictionary"))
joined = values(joined_enumeration_spans,
                "history of org/one and org-two/two, with timelines")
gate("identifier enumerations join into one string",
     "org/one,org-two/two" in joined, joined)
gate("an ordinary conjunction is not a joined argument",
     not values(joined_enumeration_spans, "salt and pepper"),)
gate("the organ contributes readers to the extraction set",
     address_spans in EXTRA_READERS and len(EXTRA_READERS) >= 6)

# -- affinity ---------------------------------------------------------------
gate("a time field prefers the seconds figure",
     affinity("duration", "number", "duration", {},
              cand("number", 5, 0, 1, 1.0, unit="seconds")) >
     affinity("duration", "number", "duration", {},
              cand("number", 440, 0, 3, 1.0, unit="Hz")))
gate("a location field refuses a unit word",
     affinity("location", "value", "location", {},
              cand("unit", "fahrenheit", 0, 10, 1.0),
              tags={"place"}) == 0.0)
gate("a location field takes a place",
     affinity("location", "value", "location", {},
              cand("place", "San Francisco", 0, 13, 3.0),
              tags={"place"}) == 1.0)

# -- normalization ----------------------------------------------------------
gate("a number field loses its unit",
     normalize_value("radius", "10cm", "number") == 10)
gate("a unit field keeps only the unit",
     normalize_value("unit", "10cm", "value") == "cm")
gate("a fraction field reads a percent as a fraction",
     normalize_value("confidence_level", "95%", "number") == 0.95)
gate("a date field keeps the request's own surface",
     normalize_value("date", "December 13, 2019", "value")
     == "December 13, 2019")
gate("an array field parses a literal string",
     normalize_value("interval", "[1, 3]", "value",
                     meta={"type": "array"}) == [1, 3])

# -- bind_fields: fill, correct, never downgrade ----------------------------
fields = ["time"]
r = bind_fields(
    [cand("number", 600, 80, 83, 1.0, unit="seconds"),
     cand("number", 2020, 20, 24, 1.0)],
    fields, {"time": ["number"]}, required=fields,
    existing={"time": 2020}, base_of={"time": "number"},
    anchor_of={"time": "time"})
gate("a figure with the field's unit corrects a bare one",
     r["bindings"].get("time", {}).get("value") == 600, r)

r = bind_fields(
    [cand("number", 440, 0, 3, 1.0, unit="Hz"),
     cand("number", 5, 10, 11, 1.0, unit="seconds")],
    ["frequency", "duration"], {"frequency": ["number"],
                                "duration": ["number"]},
    required=["frequency", "duration"],
    existing={"frequency": 5, "duration": 440},
    base_of={"frequency": "number", "duration": "number"})
gate("two swapped figures are put back in their own arguments",
     r["bindings"].get("frequency", {}).get("value") == 440
     and r["bindings"].get("duration", {}).get("value") == 5, r)

r = bind_fields(
    [cand("number", 20, 0, 2, 1.0, unit="kg"),
     cand("number", 15, 10, 12, 1.0, unit="kg")],
    ["mass1", "mass2"], {"mass1": ["number"], "mass2": ["number"]},
    required=["mass1", "mass2"],
    existing={"mass1": 20, "mass2": 20},
    base_of={"mass1": "number", "mass2": "number"})
gate("a duplicated figure is corrected on the later argument",
     r["bindings"].get("mass2", {}).get("value") == 15
     and "mass1" not in r["bindings"], r)

r = bind_fields(
    [cand("place", "Tel Aviv", 0, 8, 3.0)],
    ["location"], {"location": ["place"]}, required=["location"],
    existing={"location": "Tel Aviv, Israel"},
    base_of={"location": "value"}, anchor_of={"location": "location"})
gate("a shorter span never downgrades a longer stored name",
     "location" not in r["bindings"], r)

r = bind_fields(
    [cand("title", "HSBC", 0, 4, 2.0)],
    ["financial_institution"], {"financial_institution": ["title"]},
    required=["financial_institution"],
    existing={"financial_institution": "hsbc"},
    base_of={"financial_institution": "value"})
gate("a name keeps the sentence's spelling",
     r["bindings"].get("financial_institution", {}).get("value") == "HSBC", r)

r = bind_fields(
    [cand("number", 2, 40, 41, 1.0)],
    ["medium_permittivity"], {"medium_permittivity": ["number"]},
    required=[], existing={"medium_permittivity": 2},
    base_of={"medium_permittivity": "number"})
gate("an optional argument is not pruned unless asked",
     "medium_permittivity" not in r["bindings"] and not r["pruned"], r)
r = bind_fields(
    [cand("number", 5, 40, 41, 1.0)],
    ["medium_permittivity"], {"medium_permittivity": ["number"]},
    required=[], existing={"medium_permittivity": 2},
    base_of={"medium_permittivity": "number"}, prune_optional=True)
gate("an unmentioned optional figure is pruned when asked",
     r["pruned"] and r["pruned"][0]["field"] == "medium_permittivity", r)

print("CALL-BINDER-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)

# -- reconciliation rules measured on the BFCL full suite -------------------
gate("a figure is not a place, whatever span shape it has",
     affinity("location", "value", "location", {},
              cand("code", "67813", 0, 5, 5.0), tags={"place"}) == 0.0)
r = bind_fields(
    [cand("temporal", "January 1, 2021", 10, 26, 4.0)],
    ["start_date"], {"start_date": ["temporal"]}, required=["start_date"],
    existing={"start_date": "01-01-2021"},
    base_of={"start_date": "value"}, anchor_of={"start_date": "start_date"})
gate("a stated date is not replaced by another spelling of it",
     "start_date" not in r["bindings"], r)
r = bind_fields(
    [cand("place", "Alpha", 0, 5, 3.0),
     cand("place", "Beta", 35, 40, 3.0),
     cand("number", 100, 30, 33, 1.0)],
    ["city", "amount"], {"city": ["place"], "amount": ["number"]},
    required=["city", "amount"], existing={"amount": 100},
    base_of={"city": "value", "amount": "number"})
gate("the value nearest the call's other values wins",
     r["bindings"].get("city", {}).get("value") == "Beta", r)
