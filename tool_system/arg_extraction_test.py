"""Schema-aware argument extraction for call tools."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from rebartools.tool_ctl import ToolCtl  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


SPEC = {
    "name": "probe_calc",
    "keywords": ["probe", "calc"],
    "strong_keywords": ["probe", "calc"],
    "verbs": {"create": ["calculate", "find", "run"]},
    "archive": "probe.json",
    "actions": ["create"],
    "fields": {
        "root_type": "value@root_type",
        "unit": "value@unit",
        "function": "value@function",
        "acceleration": "number@acceleration",
        "time": "number@time",
        "height": "number@height",
        "detailed": "boolean@detailed",
        "include_owner": "boolean@include_owner",
        "full_text": "boolean@full_text",
        "county": "value@county",
        "table": "value@table",
        "case_number": "value@case_number",
        "size": "value@size",
        "gene": "value@gene",
        "start_location": "value@start_location",
        "end_location": "value@end_location",
        "origin": "value@origin",
        "destination": "value@destination",
        "location": "value@location",
    },
    "field_meta": {
        "root_type": {
            "type": "string",
            "description": "Type of roots: 'real' or 'all'. Default is 'real'."},
        "unit": {
            "type": "string",
            "description": "The unit of measurement. Default is 'cm'."},
        "function": {
            "type": "string",
            "description": "The polynomial function as a string."},
        "time": {
            "type": "integer",
            "description": "The time in seconds that the object has been in motion."},
        "height": {
            "type": "integer",
            "description": "The height from which the object is dropped."},
    },
    "id_prefix": "pr",
    "nouns": {"specific": ["probe"], "generic": []},
    "description": "Run a probe calculation",
}


def extract_with(fields, query):
    spec = dict(SPEC)
    spec["fields"] = {"title": "keyword"}
    spec["fields"].update(fields)
    spec["field_meta"] = {}
    with tempfile.TemporaryDirectory() as d:
        ctl = ToolCtl(user="args", data=d, registry={"tools": [spec]})
        return ctl.extract(query, "probe_calc")


with tempfile.TemporaryDirectory() as tmp:
    ctl = ToolCtl(user="args", data=tmp, registry={"tools": [SPEC]})
    out = ctl.extract(
        "Find all the roots of a quadratic equation with a base of 10 units, "
        "function 3x^2 + 2x - 1, accelerating at 2 m/s^2 for 5 seconds.",
        "probe_calc")
    gate("quoted description enum fills a missing string field",
         out.get("root_type") == "all", out)
    gate("unit word from the query fills a unit field",
         out.get("unit") == "units", out)
    gate("math expression normalizes caret and survives the stop words",
         out.get("function") == "3x**2 + 2x - 1", out)
    gate("morphological anchor matches accelerating -> acceleration",
         out.get("acceleration") == 2, out)
    gate("unique description unit binds a missing numeric field",
         out.get("time") == 5, out)
    gate("description-declared enum is not invented without query evidence",
         out.get("root_type") == "all", out)

    out = ctl.extract(
        "Find detailed information and include owners information in the "
        "response for a case number CA123456 in Santa Clara county.",
        "probe_calc")
    gate("positive boolean concepts fill true",
         out.get("detailed") is True and out.get("include_owner") is True, out)
    gate("string anchor stops at a preposition",
         out.get("case_number") == "CA123456", out)
    gate("suffix field takes the phrase before its noun anchor",
         out.get("county") == "Santa Clara", out)

    out = ctl.extract(
        "Find records in user table where age is greater than 25.",
        "probe_calc")
    gate("pre-noun value fills the table field",
         out.get("table") == "user", out)

    out = ctl.extract(
        "Run the model on the gene 'BRCA1' and change size to 12x18.",
        "probe_calc")
    gate("quoted string and 'to' separator extract their values",
         out.get("gene") == "BRCA1" and out.get("size") == "12x18", out)

    out = ctl.extract(
        "Find the case details. Don't return full text for the judge.",
        "probe_calc")
    gate("contraction negation suppresses a boolean presence fill",
         "full_text" not in out, out)

    out = ctl.extract(
        "Calculate the result of an acceleeration of 9.8 within 5 seconds "
        "and use unit inches.",
        "probe_calc")
    gate("one-slip anchor spelling binds the number",
         out.get("acceleration") == 9.8, out)

    out = ctl.extract(
        "Calculate the result when accelerated at a rate of 9.8 m/s^2.",
        "probe_calc")
    gate("numeric separator accepts a descriptive rate phrase",
         out.get("acceleration") == 9.8, out)

    out = extract_with(
        {"initial_velocity": "number@initial_velocity"},
        "Calculate the final speed when started from rest and accelerated "
        "at a rate of 2 m/s^2.")
    gate("from rest binds a zero initial velocity",
         out.get("initial_velocity") == 0, out)

    out = extract_with(
        {"rating_unit": "value@rating_unit"},
        "Give it four stars.")
    gate("rating unit takes stars from a rating phrase",
         out.get("rating_unit") == "stars", out)

    out = ctl.extract(
        "Calculate the result for an object dropped from 100 m.",
        "probe_calc")
    gate("description phrase before the number binds height",
         out.get("height") == 100, out)

    out = extract_with(
        {"start_location": "value@start_location",
         "end_location": "value@end_location"},
        "Get directions from Sydney to Melbourne using the fastest route.")
    gate("from/to roles bind start and end locations",
         out.get("start_location") == "Sydney"
         and out.get("end_location") == "Melbourne", out)

    out = extract_with(
        {"origin": "value@origin", "destination": "value@destination"},
        "Find the distance between New York City and Washington D.C.")
    gate("between roles bind origin and destination",
         out.get("origin") == "New York City"
         and out.get("destination") == "Washington D.C.", out)

    out = extract_with(
        {"location": "value@location"},
        "Find the library in Boston, Massachusetts with English books.")
    gate("location role keeps a comma-separated place phrase",
         out.get("location") == "Boston, Massachusetts", out)

    out = extract_with(
        {"artist": "value@artist"},
        "Play some songs by Taylor Swift.")
    gate("artist role takes the name after by",
         out.get("artist") == "Taylor Swift", out)

    out = extract_with(
        {"substance": "value@substance"},
        "What is the melting point of water at one atmosphere?")
    gate("substance role takes the noun after of",
         out.get("substance") == "water", out)

    out = extract_with(
        {"restaurant_name": "value@restaurant_name"},
        "Book a table at Luigi's Italian Kitchen.")
    gate("venue role takes the place after at",
         out.get("restaurant_name") == "Luigi's Italian Kitchen", out)

    out = extract_with(
        {"date": "value@date"},
        "What is the weather tomorrow?")
    gate("date role takes an explicit temporal phrase",
         out.get("date") == "tomorrow", out)

    out = extract_with(
        {"timerange": "value@timerange"},
        "What is the weather in 6 weeks?")
    gate("date role takes an explicit relative range",
         out.get("timerange") == "in 6 weeks", out)

    out = extract_with(
        {"start_time": "value@start_time"},
        "Schedule a meeting at 5:30 pm.")
    gate("time role takes an explicit clock phrase",
         out.get("start_time") == "5:30 pm", out)

print("ARG-EXTRACTION-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
