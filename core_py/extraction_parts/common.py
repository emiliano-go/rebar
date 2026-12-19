"""Typed extraction and resolution (ToolCtl mixin)."""
import functools
import math
import re
from core_py.shared import (DAY_PARTS, NUM_WORDS, RE_FIGURE, RE_ISO, RE_MONEY, RE_TIME, _one_slip,
                     RE_MONEY_BARE, RE_PERSON, RE_PERSON_ANY, RE_PLACE,
                     STATED_MONTHS, STATED_SINCE_RE, _NOT_A_PERSON, _noun_rx,
                     possessive_tail, figure_value, _FIGURE_RX, registry_vocabulary,
                     state_word_index, WEEKDAY_NAMES, topic_text, RE_FIGURE_SCI,
                     number_value)
from core_py.extraction_roles import currency_value, role_value
from core_py.shared_words import cap_run, DATE_WORDS, WEEK
from core_py import temporal
from core_py.extraction_values import (named_fill, _NUMBER_RX,
                                       _number_of, _measure_at,
                                       _target_unit, _unit_factor,
                                       word_number, percent_adjust,
                                       date_value_fill, _WORD_NUM_START,
                                       list_chunks)
from core_py.extraction_bind import bind_missing
_AMOUNT = re.compile("(%s)" % RE_FIGURE)
_ALNUM_RX = re.compile(r"[a-z0-9]+")
@functools.lru_cache(maxsize=8192)
def _title_tokens(title):
    return frozenset(_ALNUM_RX.findall(title))
_VALUE_STOP = (
    "and|or|with|without|where|when|while|for|given|using|of|in|on|at|to|"
    "from|by|that|which|who|whose|as|during|within|over|under|between|"
    "through|about|per|than|if|into|onto|upon|is|are|equals")
_VALUE_STOP_START = set(_VALUE_STOP.split("|"))
_UNIT_RE = re.compile(
    r"\b(inches?|centimeters?|centimetres?|millimeters?|millimetres?|"
    r"meters?|metres?|kilometers?|kilometres?|miles?|"
    r"feet|foot|ft|cm|mm|km|kg|kilograms?|grams?|grammes?|pounds?|lbs?|"
    r"units?|dozens?|"
    r"celsius|fahrenheit|kelvin|joules?|liters?|litres?|milliliters?|"
    r"millilitres?|ml|cl|dl|g|gr|oz|ounces?|cups?|pints?|quarts?|"
    r"gallons?|tablespoons?|tbsp|teaspoons?|tsp|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|degrees?)\b",
    re.I)
_ALIAS_STOP = {
    "this", "that", "which", "with", "from", "into", "over", "under",
    "given", "used", "value", "values", "number", "numbers", "object",
    "total", "input", "output", "result", "results", "string", "integer",
    "float", "boolean", "array", "time", "duration", "amount", "count",
    "default", "optional", "parameter", "specified", "represented", "the",
    "and", "for", "are", "was", "were", "has", "have", "its", "their",
}
def parse_time(t):
    t = t.strip().lower().replace(".", "")
    if t == "noon":
        return "12:00"
    if t == "midnight":
        return "00:00"
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", t)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or "00"), m.group(3)
    if not 0 <= mi <= 59:
        return None
    if ap:
        if not 1 <= h <= 12:
            return None
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
    elif not 0 <= h <= 23:
        return None
    return "%02d:%02d" % (h, mi)
