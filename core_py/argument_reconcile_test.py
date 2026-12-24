#!/usr/bin/env python3
"""Unit checks for schema-conditioned argument reconciliation."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core_py"))

import argument_reconcile as R  # noqa: E402

fails = 0


def check(cond, why):
    global fails
    if cond:
        print("PASS", why)
    else:
        fails += 1
        print("FAIL", why)


# -- normalization ----------------------------------------------------------
check(R.normalize_value("7.0", {"type": "integer"}) == 7,
      "an integral number string coerces to integer")
check(R.normalize_value("10cm", {"type": "string"}) == "10cm",
      "a string with a unit is not truncated to a number")
check(R.normalize_value('"userInputField"', {"type": "string"})
      == "userInputField", "surrounding quotes are removed from a string")
check(R.normalize_value("true", {"type": "boolean"}) is True,
      "boolean string coerces")
check(R.normalize_value("[1, 2]", {"type": "array"}) == [1, 2],
      "list literal string coerces")
check(R.normalize_value("{'a': 1}", {"type": "dict"}) == {"a": 1},
      "dict literal string coerces")

# -- enum / description candidates -----------------------------------------
prop = {"type": "string", "description":
        "The format. Can be 'list' or 'dictionary'."}
fn = {"name": "prime_factorize",
      "parameters": {"type": "dict", "required": ["return_type"],
                     "properties": {"return_type": prop}}}
call = {"prime_factorize": {"return_type": "number 60"}}
out = R.reconcile_calls(
    "Return them in the form of dictionary", [call],
    {"prime_factorize": (fn, {}, [])})
check(out[0]["prime_factorize"]["return_type"] == "dictionary",
      "a stated description candidate replaces a leaked value")

# -- optional pruning -------------------------------------------------------
fn2 = {"name": "calculate_area_under_curve",
       "parameters": {"type": "dict", "required": ["function"],
                      "properties": {
                          "function": {"type": "string"},
                          "method": {"type": "string"}}}}
call2 = {"calculate_area_under_curve":
         {"function": "x**2", "method": "value is"}}
out = R.reconcile_calls("Calculate the area under y=x**2", [call2],
                        {"calculate_area_under_curve": (fn2, {}, [])})
check("method" not in out[0]["calculate_area_under_curve"],
      "an ungrounded optional string is pruned")
call3 = {"calculate_area_under_curve":
         {"function": "x**2", "method": "trapezoidal"}}
out = R.reconcile_calls("Calculate the area using trapezoidal method", [call3],
                        {"calculate_area_under_curve": (fn2, {}, [])})
check(out[0]["calculate_area_under_curve"].get("method") == "trapezoidal",
      "a stated optional method is kept")
fn3 = {"name": "f",
       "parameters": {"type": "dict", "required": [],
                      "properties": {"date": {"type": "string",
                                              "description":
                                              "format YYYY-MM-DD"}}}}
call4 = {"f": {"date": "2023-04-25"}}
out = R.reconcile_calls("forecast tomorrow", [call4], {"f": (fn3, {}, [])})
check(out[0]["f"].get("date") == "2023-04-25",
      "a date-looking optional value is not pruned")

# -- dates ------------------------------------------------------------------
check(R.parse_dates("on the 2nd of march 2023")[0]["d"] == 2,
      "ordinal day parses")
check(R.format_date(R.parse_dates("15th of March, 2024")[0]
                    and __import__("datetime").date(2024, 3, 15),
                    "dd/mm/yyyy") == "15/03/2024",
      "dd/mm/yyyy hint formats the date")
rel = R.relative_date(
    "upcoming Wednesday, today is Monday April 25th 2023")
check(rel is not None and rel.isoformat() == "2023-04-27",
      "upcoming weekday is computed from the stated today date")
fn_date = {"name": "book_flight",
           "parameters": {"type": "dict",
                          "required": ["departure_time"],
                          "properties": {
                              "departure_time": {
                                  "type": "string",
                                  "description":
                                  "departure time in the format of "
                                  "'dd/mm/yyyy'"}}}}
call = {"book_flight": {"departure_time": "March"}}
out = R.reconcile_calls("departing on the 15th of March, 2024", [call],
                        {"book_flight": (fn_date, {}, [])})
check(out[0]["book_flight"]["departure_time"] == "15/03/2024",
      "date field uses the schema's format hint")

# -- places -----------------------------------------------------------------
fn_split = {"name": "weather",
            "parameters": {"type": "dict", "required": ["city", "country"],
                           "properties": {"city": {"type": "string",
                                                   "description":
                                                   "The name of the city."},
                                          "country": {"type": "string",
                                                      "description":
                                                      "The country."}}}}
call = {"weather": {"city": "Tokyo, Japan", "country": "humidity"}}
out = R.reconcile_calls("weather in Tokyo, Japan", [call],
                        {"weather": (fn_split, {}, [])})
check(out[0]["weather"]["city"] == "Tokyo"
      and out[0]["weather"]["country"] == "Japan",
      "a city/country schema splits a stated City, Country")
fn_loc = {"name": "get_current_weather",
          "parameters": {"type": "dict", "required": ["location"],
                         "properties": {
                             "location": {
                                 "type": "string",
                                 "description":
                                 "location in the format of 'City, State' "
                                 "or 'City, Country'"}}}}
call = {"get_current_weather": {"location": "Riga"}}
out = R.reconcile_calls("I'm at Riga, Latvia, current temperature?",
                        [call], {"get_current_weather": (fn_loc, {}, [])})
check(out[0]["get_current_weather"]["location"] == "Riga, Latvia",
      "a location field expands to the stated City, Country")
fn_city = {"name": "weather",
           "parameters": {"type": "dict", "required": ["city"],
                          "properties": {"city": {
                              "type": "string",
                              "description": "The name of the city."}}}}
call = {"weather": {"city": "Pittsburgh, PA"}}
out = R.reconcile_calls("weather in Pittsburgh", [call],
                        {"weather": (fn_city, {}, [])})
check(out[0]["weather"]["city"] == "Pittsburgh, PA",
      "a lone city field keeps a stated City, State")

# -- command / text / URL ---------------------------------------------------
fn_cmd = {"name": "cmd_controller.execute",
          "parameters": {"type": "dict", "required": ["command"],
                         "properties": {"command": {
                             "type": "string",
                             "description": "The system command to run."}}}}
call = {"cmd_controller.execute": {"command": "cmd_controller_execute"}}
out = R.reconcile_calls("current time using the command echo %time%",
                        [call], {"cmd_controller.execute": (fn_cmd, {}, [])})
check(out[0]["cmd_controller.execute"]["command"] == "echo %time%",
      "a command field takes the stated command text")
fn_text = {"name": "todo_add",
           "parameters": {"type": "dict", "required": ["content"],
                          "properties": {"content": {
                              "type": "string",
                              "description": "The text description."}}}}
call = {"todo_add": {"content": "todo_add"}}
out = R.reconcile_calls(
    "create todo with content go for shopping at 9 pm", [call],
    {"todo_add": (fn_text, {}, [])})
check(out[0]["todo_add"]["content"] == "go for shopping at 9 pm",
      "a text field takes the stated content phrase")
fn_url = {"name": "requests.get",
          "parameters": {"type": "dict", "required": ["url"],
                         "properties": {"url": {"type": "string",
                                                "description": "URL"}}}}
call = {"requests.get": {"url": "s://example.com/device.json"}}
out = R.reconcile_calls(
    "fetch https://example.com/device.json?", [call],
    {"requests.get": (fn_url, {}, [])})
check(out[0]["requests.get"]["url"] == "https://example.com/device.json",
      "a malformed URL is restored to the stated URL")


# -- year hint and non-date rejection --------------------------------------
check(R.reconcile_calls(
    "weather on the 4th of July this year, it's 2023 right now",
    [{"f": {"date": "2026-07-04"}}],
    {"f": ({"name": "f", "parameters": {
        "type": "dict", "required": ["date"],
        "properties": {"date": {"type": "string",
                                "description": "format YYYY-MM-DD"}}}},
           {}, [])})[0]["f"]["date"] == "2023-07-04",
      "a stated year anchors a date that omitted its own year")


# -- quoted value beats a description label ---------------------------------
fn_q = {"name": "doesEmailInputExist", "parameters": {
    "type": "dict", "required": ["inputName"],
    "properties": {"inputName": {
        "type": "String",
        "description": "The value of the 'name' attribute to look for."}}}}
out = R.reconcile_calls(
    "includes an input with the name attribute 'emailAddress'?",
    [{"doesEmailInputExist": {"inputName": "emailAddress"}}],
    {"doesEmailInputExist": (fn_q, {}, [])})
check(out[0]["doesEmailInputExist"]["inputName"] == "emailAddress",
      "an explicitly quoted value is not replaced by a description label")

# -- date roles read the description too ------------------------------------
fn_d = {"name": "dateDiff", "parameters": {
    "type": "dict", "required": ["r", "e"],
    "properties": {
        "r": {"type": "String", "description": "The start date."},
        "e": {"type": "String", "description": "The end date."}}}}
out = R.reconcile_calls(
    "difference in days between the dates '2023-04-01' and '2023-04-15'?",
    [{"dateDiff": {"r": "2023-04-01", "e": "2023-04-15"}}],
    {"dateDiff": (fn_d, {}, [])})
check(out[0]["dateDiff"]["r"] == "2023-04-01"
      and out[0]["dateDiff"]["e"] == "2023-04-15",
      "start/end date roles come from the descriptions")

# -- call envelope preserved ------------------------------------------------
check(R.reconcile_calls("whatever", [{"unknown_tool": {"a": 1}}], {})
      == [{"unknown_tool": {"a": 1}}],
      "an unknown function call is left untouched")

print("ARGUMENT-RECONCILE-TEST-OK" if not fails else "FAILURES=%d" % fails)
sys.exit(1 if fails else 0)
