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
        "Calculate the result for an object dropped from 100 m.",
        "probe_calc")
    gate("description phrase before the number binds height",
         out.get("height") == 100, out)

print("ARG-EXTRACTION-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
