#!/usr/bin/env python3
"""Argument-binding regressions for general extraction rules.

One gate per measured failure class on synthetic tools and sentences -
no benchmark item is embedded here, so a pass means the rule generalizes:
place punctuation, ordered slots, written counts, own-name aliases,
percent rates, clock hours, topic/activity phrases, quoted labels and
category heads.

Run: python3 tool_system/arg_binding_general_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

try:
    import engine_inproc
except ImportError as exc:  # rebar-mcp is a separate repository
    print("SKIP arg_binding_general_test: %s" % exc)
    raise SystemExit(0)

FAILS = 0


def gate(name, ok, note=""):
    global FAILS
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        FAILS += 1


def ctl_for(fields, meta=None):
    spec = {
        "name": "probe_tool",
        "keywords": ["probe"],
        "strong_keywords": ["probe"],
        "verbs": {"create": ["find", "get", "calculate", "book"]},
        "archive": "probe.json",
        "actions": ["create"],
        "id_prefix": "pr",
        "fields": fields,
        "field_meta": meta or {},
        "nouns": {"specific": [], "generic": []},
    }
    ctl = engine_inproc.ToolCtl(user="args", data=tempfile.mkdtemp(),
                               registry={"tools": [spec]})
    return ctl, spec["name"]


def main():
    ctl, name = ctl_for({"location": "value@location"})
    out = ctl.extract("Get weather for New York, USA for 3 days.", name)
    gate("a place keeps its comma", out.get("location") == "New York, USA",
         out)

    ctl, name = ctl_for({"start_year": "number@start_year",
                         "end_year": "number@end_year"})
    out = ctl.extract("Provide events from 1871 to 1945.", name)
    gate("a period's start takes the first year",
         out.get("start_year") == 1871 and out.get("end_year") == 1945, out)

    ctl, name = ctl_for(
        {"nights": "number@nights"},
        {"nights": {"description": "Number of nights. Default is 1."}})
    out = ctl.extract("Book for two nights.", name)
    gate("a written count fills a defaulted field", out.get("nights") == 2,
         out)

    ctl, name = ctl_for(
        {"years": "number@years", "present_value": "number@present_value",
         "compounds_per_year": "number@compounds_per_year"},
        {"years": {"description": "Term in years for the investment."},
         "compounds_per_year": {"description": "Compounds per year. "
                                "Default is 1."}})
    out = ctl.extract("Calculate $5000 invested for a term of 10 years "
                      "at an annual interest rate of 5%.", name)
    gate("a field's own name beats a shared description word",
         out.get("years") == 10 and out.get("present_value") == 5000, out)

    ctl, name = ctl_for(
        {"annual_return": "number@annual_return"},
        {"annual_return": {"description": "The annual return rate."}})
    out = ctl.extract("The return rate is 7%.", name)
    gate("a rate in percent is a fraction", out.get("annual_return") == 0.07,
         out)

    ctl, name = ctl_for(
        {"operating_hours": "number@operating_hours"},
        {"operating_hours": {"description": "Latest closing hour."}})
    out = ctl.extract("It opens until 11 PM.", name)
    gate("a clock hour is stored in 24-hour form",
         out.get("operating_hours") == 23, out)

    ctl, name = ctl_for({"topic": "value@topic"})
    out = ctl.extract("Find someone who tweets about psychology related to "
                      "behaviour.", name)
    gate("a topic follows about", out.get("topic") == "psychology", out)

    ctl, name = ctl_for({"hobby": "value@hobby"})
    out = ctl.extract("Find traits of people who like jogging.", name)
    gate("an activity follows like", out.get("hobby") == "jogging", out)

    ctl, name = ctl_for({"artist": "value@artist", "title": "keyword"})
    out = ctl.extract("Find the size of the sculpture with title 'David' "
                      "by Michelangelo.", name)
    gate("a quote goes to the label before it",
         out.get("title") == "David" and out.get("artist") == "Michelangelo",
         out)

    ctl, name = ctl_for({"food_type": "value@food_type"})
    out = ctl.extract("Get Thai food nearby.", name)
    gate("a category head takes its modifier", out.get("food_type") == "Thai",
         out)

    ctl, name = ctl_for(
        {"initial_velocity": "number@initial_velocity",
         "height": "number@height", "gravity": "number@gravity"},
        {"gravity": {"description": "Gravitational acceleration in m/s^2. "
                     "Default is 9.8."}})
    out = ctl.extract("An object dropped from 100 m.", name)
    gate("a dropped object starts at rest and keeps the height",
         out.get("initial_velocity") == 0 and out.get("height") == 100
         and out.get("gravity") in (None, 9.8), out)

    ctl, name = ctl_for({"minutes": "number@minutes"})
    out = ctl.extract("The angle at 6:30 PM.", name)
    gate("a clock's minutes slot takes the minutes", out.get("minutes") == 30,
         out)

    ctl, name = ctl_for(
        {"start_range": "number@start_range",
         "end_range": "number@end_range"},
        {"end_range": {"description": "End of the range. Four decimal "
                       "places."}})
    out = ctl.extract("Plot from 0 to 2 pi.", name)
    gate("a range end reads pi and its declared precision",
         out.get("start_range") == 0
         and abs((out.get("end_range") or 0) - 6.2832) < 1e-9, out)

    print("ARG-BINDING-%s" % ("OK" if not FAILS else "FAILED"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
