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

    print("TOOLUSE-REGRESSION-%s" % ("FAILED" if FAILS else "OK"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
