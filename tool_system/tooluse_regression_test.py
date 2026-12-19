#!/usr/bin/env python3
"""Tool-use accuracy regressions: number reading, slot binding, naming.

One gate per measured failure class, on synthetic tools and sentences - no
benchmark item is embedded here, so a pass means the rule generalizes.

  1. number lexer        scientific notation, magnitude words, x 10^n
  2. unit binding        a description's unit converts an attached unit
                         (50mH -> 0.05 H, 5ft 10in -> 70 in)
  3. exponent boundary   "m/s^2" is a unit tail, not a second value
  4. keyword aliasing    a name-form tail another tool also says does not
                         outvote the tool that owns the sentence
  5. named entity copy   a company/place the sentence names fills its slot
  6. quoted argument     a backticked id is an argument; defaults fill the rest
  7. create naming       a create that names its subject in ordinary words is
                         not refused as unnamed
  8. currency gate       a sentence that is not a conversion never reaches the
                         conversion grammar

Run: python3 tool_system/tooluse_regression_test.py
"""
import json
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
    print("SKIP tooluse_regression_test: %s" % exc)
    raise SystemExit(0)

from core_py.shared import number_value  # noqa: E402
from core_py.shared_words import cap_run  # noqa: E402
from core_py.currency_words import conversion_candidate  # noqa: E402

FAILS = 0


def gate(name, ok, note=""):
    global FAILS
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:200]))
    if not ok:
        FAILS += 1


def ctl_for(specs):
    return engine_inproc.ToolCtl(user="regress", data=tempfile.mkdtemp(),
                                registry={"tools": specs})


CALL = {
    "name": "circuit_calc",
    "keywords": ["circuit", "resonant"],
    "strong_keywords": ["circuit"],
    "verbs": {"create": ["calculate", "compute"]},
    "archive": "circuit.json",
    "actions": ["create"],
    "id_prefix": "cc",
    "fields": {
        "inductance": "number@inductance",
        "capacitance": "number@capacitance",
        "height": "number@height",
        "acceleration": "number@acceleration",
        "population": "number@population",
        "charge1": "number@charge1",
        "charge2": "number@charge2",
        "company": "value@company",
        "country": "value@country",
        "dna_id": "value@dna_id",
        "format": "value@format",
        "upstream": "number@upstream",
    },
    "field_meta": {
        "inductance": {"description": "The inductance (L) in henries (H)."},
        "capacitance": {"description": "The capacitance (C) in farads (F)."},
        "height": {"description": "Height of the person in inches."},
        "format": {"description": "Optional format (default to 'fasta')."},
        "upstream": {"description": "Base pairs upstream (default to 0)."},
    },
    "nouns": {"specific": [], "generic": []},
}


def main():
    # 1. number lexer
    gate("scientific notation", number_value("1e-9") == 1e-9,
         number_value("1e-9"))
    gate("multiplication form", number_value("8.99 x 10^9") == 8.99e9,
         number_value("8.99 x 10^9"))
    gate("magnitude word", number_value("213 million") == 213000000,
         number_value("213 million"))
    gate("grouped thousands", number_value("1,500") == 1500,
         number_value("1,500"))

    ctl = ctl_for([CALL])
    name = CALL["name"]

    # 2. unit binding
    out = ctl.extract("resonant circuit with inductance of 50mH and "
                      "capacitance of 100\u00b5F", name)
    gate("description unit converts mH", out.get("inductance") == 0.05, out)
    gate("description unit converts uF",
         abs((out.get("capacitance") or 0) - 0.0001) < 1e-12, out)
    out = ctl.extract("height 5ft 10in", name)
    gate("compound feet/inches to inches", out.get("height") == 70, out)

    # 3. exponent boundary
    out = ctl.extract("acceleration 9.8 m/s^2", name)
    gate("unit exponent is not a value",
         out.get("acceleration") == 9.8
         and not any(v == 2 for v in out.values()
                     if isinstance(v, (int, float))), out)

    # 4. keyword aliasing
    rate = {
        "name": "rate_book", "keywords": ["rate", "book", "novel"],
        "strong_keywords": ["rate"], "archive": "rate.json",
        "id_prefix": "rb", "actions": ["create"],
        "fields": {"title": "keyword"}, "nouns": {"specific": [],
                                                 "generic": []},
    }
    restaurant = {
        "name": "book_restaurant", "keywords": ["book", "restaurant",
                                                "table"],
        "strong_keywords": ["restaurant"], "archive": "book.json",
        "id_prefix": "br", "actions": ["create"],
        "fields": {"title": "keyword"}, "nouns": {"specific": [],
                                                 "generic": []},
    }
    rctl = ctl_for([rate, restaurant])
    gate("shared name-form tail does not steal the route",
         rctl.route("book a table for two") == "book_restaurant",
         rctl.route("book a table for two"))

    # 5. named entity copy
    out = ctl.extract("Find the NASDAQ price for the company Amazon", name)
    gate("named company is copied into its slot",
         out.get("company") == "Amazon", out)
    gate("capitalized name keeps connectors",
         cap_run("Twist in the Tale next week") == "Twist in the Tale",
         cap_run("Twist in the Tale next week"))

    # 6. quoted argument + defaults
    out = ctl.extract("Retrieve the sequence with id `DNA123`.", name)
    gate("quoted id fills its slot", out.get("dna_id") == "DNA123", out)
    gate("declared default fills an omitted arg",
         out.get("format") == "fasta" and out.get("upstream") == 0, out)

    # scientific numbers in a positional fill
    pair = dict(CALL, name="pair_calc", keywords=["bodies"],
                strong_keywords=["bodies"], archive="pair.json",
                id_prefix="pc",
                fields={"charge1": "number@charge1",
                        "charge2": "number@charge2"},
                field_meta={})
    pctl = ctl_for([pair])
    out = pctl.extract("two bodies of 1e-9 and 2e-9", pair["name"])
    gate("scientific values fill numbered slots",
         out.get("charge1") == 1e-9 and out.get("charge2") == 2e-9, out)

    # 7. create naming
    album = {
        "name": "album_tool", "keywords": ["album", "playlist"],
        "strong_keywords": ["album"], "archive": "album.json",
        "id_prefix": "al", "actions": ["create"],
        "fields": {"title": "keyword", "playlist": "value@playlist"},
        "nouns": {"specific": [], "generic": []},
    }
    actl = ctl_for([album])
    r = actl.handle("add the live album to my Road Trip playlist")
    gate("create names its subject in ordinary words",
         r.get("reason") != "no_subject", r)

    # 8. currency gate
    gate("miles are not a conversion",
         not conversion_candidate(
             "What is the carbon footprint of a car driving 1500 miles "
             "in a year?"))
    gate("an explicit conversion still is",
         conversion_candidate("convert 100 USD to EUR"))

    # 9. written numbers, percentages and schema-declared dates
    from core_py.extraction_values import word_number
    gate("written number", word_number("twenty five") == (25, 11),
         word_number("twenty five"))
    gate("written number stops at its noun",
         word_number("two bodies") == (2, 3), word_number("two bodies"))
    gate("written magnitude",
         (word_number("three million") or (None,))[0] == 3000000,
         word_number("three million"))

    pct = {
        "name": "pct_tool", "keywords": ["pct"], "strong_keywords": ["pct"],
        "archive": "pct.json", "id_prefix": "pt", "actions": ["create"],
        "fields": {"ratio": "number@ratio", "score": "number@score"},
        "field_meta": {
            "ratio": {"description": "Rate as a decimal fraction."},
            "score": {"description": "Score in percentage points."}},
        "nouns": {"specific": [], "generic": []},
    }
    pctl = ctl_for([pct])
    out = pctl.extract("ratio 25% and score 25%", pct["name"])
    gate("percent follows the schema's form",
         out.get("ratio") == 0.25 and out.get("score") == 25, out)

    dtool = {
        "name": "date_tool", "keywords": ["stay"], "strong_keywords": ["stay"],
        "archive": "stay.json", "id_prefix": "st", "actions": ["create"],
        "fields": {"start_date": "value@start_date",
                   "end_date": "value@end_date"},
        "field_meta": {
            "start_date": {"description": "Check in. Format: yyyy-mm-dd."},
            "end_date": {"description": "Check out. Format: yyyy-mm-dd."}},
        "nouns": {"specific": [], "generic": []},
    }
    dctl = ctl_for([dtool])
    out = dctl.extract("stay from 2023 April 4th to April 8th",
                       dtool["name"])
    gate("date range normalized to the declared format",
         out.get("start_date") == "2023-04-04"
         and out.get("end_date") == "2023-04-08", out)
    gate("year-first numeric date",
         dctl.ex_date("2022/08/16") == "2022-08-16",
         dctl.ex_date("2022/08/16"))
    gate("day-month-year name date",
         dctl.ex_date("11 March 2022") == "2022-03-11",
         dctl.ex_date("11 March 2022"))

    # 10. one call per request: commas separate arguments, not records
    qspec = {
        "name": "quad_calc", "keywords": ["quadratic"],
        "strong_keywords": ["quadratic"], "verbs": {"create": ["solve"]},
        "archive": "quad.json", "id_prefix": "qd", "actions": ["create"],
        "fields": {"a": "number@a", "b": "number@b", "c": "number@c"},
        "nouns": {"specific": [], "generic": []},
    }
    qctl = ctl_for([qspec])
    r = qctl.handle("solve the quadratic with a=1, b=-3, c=2")
    rec = (r.get("records") or [r.get("record") or {}])
    gate("one call per request, not one record per argument",
         len(rec) == 1 and rec[0].get("a") == 1 and rec[0].get("b") == -3
         and rec[0].get("c") == 2, r)

    # 11. a rate written with % is a fraction unless the schema says percent
    rate_spec = {
        "name": "rate_calc", "keywords": ["rate"], "strong_keywords": ["rate"],
        "verbs": {"create": ["calculate"]}, "archive": "rate2.json",
        "id_prefix": "rt", "actions": ["create"],
        "fields": {"interest": "number@interest",
                   "discount": "number@discount"},
        "field_meta": {
            "interest": {"description": "The annual interest rate."},
            "discount": {"description": "Discount as a percentage."}},
        "nouns": {"specific": [], "generic": []},
    }
    rctl2 = ctl_for([rate_spec])
    out = rctl2.extract("interest 5% and discount 5%", rate_spec["name"])
    gate("rate percent is a fraction, percentage stays a number",
         out.get("interest") == 0.05 and out.get("discount") == 5, out)

    # 12. a range's second date survives a comma in the first
    out = dctl.extract("stay from July 10, 2022 to July 20, 2022",
                       dtool["name"])
    gate("both ends of a comma date range",
         out.get("start_date") == "2022-07-10"
         and out.get("end_date") == "2022-07-20", out)

    # 13. a duration derives the end date
    out = dctl.extract("stay 3 nights starting from 1st June 2022",
                       dtool["name"])
    gate("duration derives the end date",
         out.get("start_date") == "2022-06-01"
         and out.get("end_date") == "2022-06-04", out)

    # 14. a declared default is not overwritten by an unclaimed number
    dspec = {
        "name": "const_calc", "keywords": ["constant"],
        "strong_keywords": ["constant"], "verbs": {"create": ["calculate"]},
        "archive": "const.json", "id_prefix": "cn", "actions": ["create"],
        "fields": {"constant": "number@constant", "distance": "number@distance"},
        "field_meta": {"constant": {"description": "Default is 8.99e9."}},
        "nouns": {"specific": [], "generic": []},
    }
    cctl = ctl_for([dspec])
    out = cctl.extract("two bodies at distance 0.05", dspec["name"])
    gate("declared default survives an unclaimed number",
         out.get("constant") == 8.99e9 and out.get("distance") == 0.05, out)

    # 15. a stated unit beats a default; a compound default is not guessed
    uspec = {
        "name": "unit_calc", "keywords": ["circle"],
        "strong_keywords": ["circle"], "verbs": {"create": ["calculate"]},
        "archive": "unit.json", "id_prefix": "un", "actions": ["create"],
        "fields": {"radius": "number@radius", "unit": "value@unit",
                   "speed": "number@speed", "speed_unit": "value@speed_unit"},
        "field_meta": {
            "unit": {"description": "The unit of measurement for the "
                                    "radius. Default is 'cm'."},
            "speed_unit": {"description": "The unit of speed. Default is "
                                          "'km/h'."}},
        "nouns": {"specific": [], "generic": []},
    }
    uctl = ctl_for([uspec])
    out = uctl.extract("circle with radius of 4 inches", uspec["name"])
    gate("stated single unit beats the default", out.get("unit") == "inches",
         out)
    out = uctl.extract("speed of 50 kilometers for 2 hours", uspec["name"])
    gate("a compound default is not replaced by one stray unit",
         out.get("speed_unit") in (None, "km/h"), out)

    # 16. the modifier in front of the field's head noun is its value
    bspec = {
        "name": "bird_find", "keywords": ["bird"],
        "strong_keywords": ["bird"], "verbs": {"create": ["find"]},
        "archive": "bird.json", "id_prefix": "bd", "actions": ["create"],
        "fields": {"color": "value@color", "habitat": "value@habitat"},
        "field_meta": {
            "color": {"description": "Color of the bird."},
            "habitat": {"description": "Habitat of the bird."}},
        "nouns": {"specific": [], "generic": []},
    }
    bctl = ctl_for([bspec])
    out = bctl.extract("identify a small green bird in forest",
                       bspec["name"])
    gate("color from the modifier before the head noun",
         out.get("color") == "green", out)
    gate("habitat from its preposition",
         out.get("habitat") == "forest", out)

    # 17. closed sets, quoted arguments, address shapes, name heads
    espec = {
        "name": "report_lookup", "keywords": ["report"],
        "strong_keywords": ["report"], "verbs": {"create": ["lookup"]},
        "archive": "report.json", "id_prefix": "rp", "actions": ["create"],
        "fields": {"detail_level": "value@detail_level",
                   "recipient": "value@recipient",
                   "cc": "value@cc",
                   "body": "value@body",
                   "museum": "value@museum"},
        "field_meta": {
            "detail_level": {"description": "How detailed. Default is "
                                            "'basic'.",
                             "enum": ["basic", "detailed"]},
            "recipient": {"description": "The email address to send to."},
            "cc": {"description": "The email address to carbon copy. "
                                  "Default is empty if not specified."},
            "body": {"description": "The body content."},
            "museum": {"description": "The name of the museum."}},
        "nouns": {"specific": [], "generic": []},
    }
    ectx = ctl_for([espec])
    out = ectx.extract("give me the report in detail", espec["name"])
    gate("a declared enum value matches by stem, not just literally",
         out.get("detail_level") == "detailed", out)
    out = ectx.extract("send it to john.doe@example.com", espec["name"])
    gate("an address field takes the mailbox, not the name before @",
         out.get("recipient") == "john.doe@example.com", out)
    gate("a prose placeholder is not stored as a default",
         "cc" not in out, out)
    out = ectx.extract("write the body 'Let's meet at 10 AM tomorrow'.",
                       espec["name"])
    gate("an apostrophe inside a quoted argument does not close it",
         out.get("body") == "Let's meet at 10 AM tomorrow", out)
    out = ectx.extract("opening hours of the Louvre Museum", espec["name"])
    gate("a capitalized head noun is part of the name",
         out.get("museum") == "Louvre Museum", out)

    pspec = {
        "name": "movie_find", "keywords": ["movie"],
        "strong_keywords": ["movie"], "verbs": {"create": ["find"]},
        "archive": "movie.json", "id_prefix": "mv", "actions": ["create"],
        "fields": {"actor_name": "value@actor_name"},
        "field_meta": {"actor_name": {"description": "The name of the "
                                                     "actor."}},
        "nouns": {"specific": [], "generic": []},
    }
    pctl2 = ctl_for([pspec])
    out = pctl2.extract("find movies starring Leonardo DiCaprio from IMDB",
                        pspec["name"])
    gate("a person is who starred, not where the data came from",
         out.get("actor_name") == "Leonardo DiCaprio", out)

    dates = pctl2.ex_dates_all(
        "book from March 10th, 2023 and from 2023 April 4th to April 8th")
    gate("a stated year attaches to its month-day",
         dates[:1] == ["2023-03-10"], dates)
    gate("a range's second end inherits the first end's year",
         dates[1:3] == ["2023-04-04", "2023-04-08"], dates)
    gate("a month and year with no day is still a date",
         pctl2.ex_dates_all("next month (April 2022)") == ["2022-04-01"],
         pctl2.ex_dates_all("next month (April 2022)"))

    print("TOOLUSE-REGRESSION-%s" % ("FAILED" if FAILS else "OK"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
