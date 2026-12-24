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

# -- typed slot repair: units, roles, magnitudes, multilingual --------------
def _one(query, name, args, props, required=()):
    fn = {"name": name, "parameters": {
        "type": "dict", "required": list(required), "properties": props}}
    return R.reconcile_calls(query, [{name: args}],
                             {name: (fn, {}, [])})[0][name]


out = _one(
    "Calculate the area given the base and height as 6cm and 10cm.",
    "area", {"base": 6, "height": 10, "unit": "10cm"},
    {"base": {"type": "integer"}, "height": {"type": "integer"},
     "unit": {"type": "string",
              "description": "The unit of measure. Defaults to 'cm'."}},
    ["base", "height"])
check(out["base"] == 6 and out["height"] == 10 and out["unit"] == "cm",
      "a numbered unit string is reduced to the unit and list order kept")

out = _one(
    "What is the temperature in celsius of Tokyo, Japan?",
    "weather", {"city": "Tokyo", "measurement": "celsius"},
    {"city": {"type": "string"},
     "measurement": {"type": "string", "description":
                     "Specify the unit: 'c' for Celsius, 'f' for Fahrenheit."}})
check(out["measurement"] == "c",
      "a stated measurement synonym maps to the schema's unit spelling")

out = _one(
    "What's the distance in milesfrom the Earth to the Moon?",
    "distance", {"unit": "km"},
    {"unit": {"type": "string",
              "description": "The unit of distance. Default is 'km'."}})
check(out["unit"] == "miles",
      "a unit stated in the request outranks the described default")

out = _one(
    "Calculate the derivative of the function 2x^2 at x = 1.",
    "derivative", {"function": "2x**2", "value": 2, "function_variable": "x"},
    {"function": {"type": "string"},
     "value": {"type": "integer",
               "description": "The value where the derivative is "
                              "calculated at."},
     "function_variable": {"type": "string"}},
    ["function", "value"])
check(out["value"] == 1, "an 'at x = 1' evaluation point fills the value slot")

out = _one(
    "Calculate the Population Density for Brazil in 2022 if the population "
    "is 213 million and the land area is 8.5 million square kilometers.",
    "density", {"country": "5 million square", "year": "2022",
                "population": 213000000, "land_area": 8},
    {"country": {"type": "string"},
     "year": {"type": "string"},
     "population": {"type": "integer"},
     "land_area": {"type": "integer",
                   "description": "The land area in square kilometers."}},
    ["country", "year", "population", "land_area"])
check(out["country"] == "Brazil" and out["land_area"] == 8500000,
      "a magnitude phrase binds its numeric slot and frees the place name")

out = _one(
    "Calculate the electromagnetic force between two charges of 5C and 7C "
    "placed 3 meters apart.",
    "force", {"charge1": 5, "charge2": 7, "distance": 3,
              "medium_permittivity": 2},
    {"charge1": {"type": "integer"}, "charge2": {"type": "integer"},
     "distance": {"type": "integer"},
     "medium_permittivity": {"type": "float", "description":
                             "Relative permittivity. Default is 8.854e-12."}},
    ["charge1", "charge2", "distance"])
check("medium_permittivity" not in out,
      "an optional scalar grounded only by an unrelated counter word is pruned")

out = _one(
    "I need a Comfort ride from 2020 Addison Street, Berkeley, CA, USA, and "
    "I can wait up to 600 seconds for it.",
    "ride", {"loc": "Addison Street, Berkeley", "type": "comfort",
             "time": 2020},
    {"loc": {"type": "string"}, "type": {"type": "string"},
     "time": {"type": "integer",
              "description": "Maximum wait time, specified in seconds."}},
    ["loc", "type", "time"])
check(out["time"] == 600,
      "a duration in seconds replaces a street number in the time slot")

out = _one(
    "Tôi cần một chuyến Uber loại 'Plus' từ địa chỉ 123 Đường Đại học, "
    "Berkeley, CA 94704 và tôi không muốn chờ quá 10 phút.",
    "ride", {"loc": "Plus", "type": "plus", "time": 123},
    {"loc": {"type": "string"}, "type": {"type": "string"},
     "time": {"type": "integer",
              "description": "Maximum wait time, in minutes."}},
    ["loc", "type", "time"])
check(out["time"] == 10,
      "a Vietnamese duration ('10 phút') binds and converts to minutes")

out = _one(
    "Find 5 restaurants nearby my location, Manhattan, offering Thai food.",
    "restaurants", {"location": "nearby", "food_type": "offering",
                    "number": 5},
    {"location": {"type": "string"}, "food_type": {"type": "string"},
     "number": {"type": "integer"}}, ["location", "food_type", "number"])
check(out["location"] == "Manhattan" and out["food_type"] == "Thai",
      "a deictic location resolves to the stated place and a type to its "
      "modifier")

out = _one(
    "Search for lawsuits related to the company 'Google' filed after "
    "January 1, 2021 in California.",
    "search", {"company": "Google", "location": "January 1",
               "status": "ongoing"},
    {"company": {"type": "string"}, "location": {"type": "string"},
     "status": {"type": "string"}})
check(out["location"] == "California",
      "a date-looking phrase in a location slot becomes the stated place")

out = _one(
    "What is the official crime rate in San Francisco in 2020?",
    "crime", {"city": "San Francisco", "state": "San Francisco, CA",
              "year": 2020},
    {"city": {"type": "string"}, "state": {"type": "string"},
     "year": {"type": "integer"}}, ["city", "state", "year"])
check(out["state"] == "CA", "a city/state value splits to the state abbr")

out = _one(
    "Predict ... with height 5ft 10in and weight 150lbs.",
    "bmi", {"height": 5, "weight": 150},
    {"height": {"type": "integer",
                "description": "The height of the person in inches."},
     "weight": {"type": "integer"}}, ["height"])
check(out["height"] == 70,
      "a compound imperial height (5ft 10in) converts and sums to inches")

out = _one(
    "Can I find the dimensions of a triangle if its three sides are 5 units, "
    "4 units and 3 units long?",
    "triangle", {"side1": 5, "side2": 5, "side3": 5},
    {"side1": {"type": "integer"}, "side2": {"type": "integer"},
     "side3": {"type": "integer"}}, ["side1", "side2", "side3"])
check([out["side1"], out["side2"], out["side3"]] == [5, 4, 3],
      "a numbered field takes its position in a coordinated run")

out = _one(
    "Calculate the future value with an annual interest rate of 5% over "
    "10 years.",
    "future", {"annual_interest_rate": 0.05, "years": 10},
    {"annual_interest_rate": {"type": "float",
                              "description": "Annual interest rate as "
                                             "a percentage."},
     "years": {"type": "integer"}})
check(out["annual_interest_rate"] == 0.05,
      "a rate already stored as a decimal fraction is not turned into 5")

out = _one(
    "Find ten major historical events related to Christianity in the 16th "
    "century sort by importance.",
    "history", {"religion": "Christianity", "century": 16,
                "sort_by": "importance", "count": 10},
    {"religion": {"type": "string"}, "century": {"type": "integer"},
     "sort_by": {"type": "string", "enum": ["importance", "chronological"]},
     "count": {"type": "integer", "default": 5,
               "description": "Number of events to return. Default is 5."}},
    ["religion", "century"])
check(out["count"] == 10,
      "a count stated as a word is not pruned as an unrelated counter")

out = _one(
    "What is the density of a substance with a mass of 45 kg and a volume "
    "of 15 m³?",
    "density", {"mass": 45, "volume": 15},
    {"mass": {"type": "integer"}, "volume": {"type": "integer"},
     "unit": {"type": "string",
              "description": "The unit of density. Default is kg/m³"}},
    ["mass", "volume"])
check("unit" not in out,
      "a missing unit slot is not filled when the request states two "
      "different unit families")
out = _one(
    "What is the density of a substance with a mass of 45 kg and a volume "
    "of 15 m³?",
    "density", {"mass": 45, "volume": 15, "unit": "kg/m³"},
    {"mass": {"type": "integer"}, "volume": {"type": "integer"},
     "unit": {"type": "string",
              "description": "The unit of density. Default is kg/m³"}},
    ["mass", "volume"])
check(out.get("unit") != "m³",
      "an existing compound unit is not replaced by a component unit")


# -- database role repair: table names, WHERE clauses, nested conditions ----
out = _one(
    "Find records in database in user table where age is greater than 25 "
    "and job is 'engineer'.",
    "database.query",
    {"table": "engineer", "conditions": ["25", "job"]},
    {"table": {"type": "string"},
     "conditions": {"type": "array", "items": {
         "type": "dict", "required": ["field", "operation", "value"],
         "properties": {
             "field": {"type": "string"},
             "operation": {"type": "string",
                           "enum": ["<", ">", "=", ">=", "<="]},
             "value": {"type": "string"}}}}},
    ["table", "conditions"])
check(out["table"] == "user" and out["conditions"] == [
    {"field": "age", "operation": ">", "value": "25"},
    {"field": "job", "operation": "=", "value": "engineer"}],
      "a WHERE clause becomes the schema's list of condition objects")

out = _one(
    "Fetch all records for students studying Science in "
    "'Bluebird High School' from the StudentDB.",
    "db_fetch_records",
    {"database_name": "Bluebird High School", "table_name": "Science",
     "conditions": {"department": "Bluebird High School",
                    "school": "' from the StudentDB"}},
    {"database_name": {"type": "string"},
     "table_name": {"type": "string"},
     "conditions": {"type": "dict", "properties": {
         "department": {"type": "string",
                        "description": "The department of students."},
         "school": {"type": "string",
                    "description": "The school students attend."}}}},
    ["database_name", "table_name", "conditions"])
check(out["database_name"] == "StudentDB"
      and out["table_name"] == "students"
      and out["conditions"] == {"department": "Science",
                                "school": "Bluebird High School"},
      "database/table names and nested school/department fields remap from "
      "their own phrases")


# -- live API repairs: units, lists, addresses, actions, quotes ------------
out = _one(
    "list file in desktop using dir Desktop",
    "cmd_controller.execute",
    {"command": "dir Desktop", "unit": "dir Desktop"},
    {"command": {"type": "string",
                 "description": "The command line instruction to execute."},
     "unit": {"type": "string", "enum": ["seconds", "milliseconds"],
              "default": "N/A",
              "description": "The unit of measurement for command execution "
                             "time."}},
    ["command"])
check(out["command"] == "dir Desktop" and "unit" not in out,
      "a command slot does not leak the command text into the unit slot")

out = _one(
    "Find a healthy lunch recipe under 500 calories that uses chicken and "
    "mushrooms.",
    "recipe_search",
    {"ingredients": ["mushrooms"], "calories": 500},
    {"ingredients": {"type": "array", "items": {"type": "string"}},
     "calories": {"type": "integer"}},
    ["ingredients", "calories"])
check(sorted(out["ingredients"]) == ["chicken", "mushrooms"],
      "an array slot takes the whole food list stated after 'uses'")

out = _one(
    "What are the current stats for LeBron James including points per game, "
    "assists, and minutes per game.",
    "player_stats",
    {"player_name": "LeBron James",
     "stats_fields": ["basketball player LeBron James including points per "
                      "game", "assists", "minutes per game"]},
    {"player_name": {"type": "string"},
     "stats_fields": {"type": "array", "items": {"type": "string"}}},
    ["player_name", "stats_fields"])
check(out["stats_fields"] == ["points per game", "assists",
                              "minutes per game"],
      "an array slot drops the lead-in before the stated list")

out = _one(
    "What is the weather at coordinates 46.603354,1.8883340 on December 13, "
    "2019?",
    "weather.by_coordinates",
    {"coordinates": [46.603354, 1.888334, 13.0, 2019.0],
     "date": "2019-12-13"},
    {"coordinates": {"type": "array",
                     "items": {"type": "array",
                               "items": {"type": "number"}}},
     "date": {"type": "string"}},
    ["coordinates"])
check(out["coordinates"] == [[46.603354, 1.888334]],
      "coordinate pairs stay nested and do not absorb the date")

out = _one(
    "Calculate cosine similarity between vector A [3, 2, 1] and vector B "
    "[1, 2, 3].",
    "cosine_similarity.calculate",
    {"vector1": [1, 2, 3], "vector2": [3, 2, 1]},
    {"vector1": {"type": "array", "items": {"type": "integer"}},
     "vector2": {"type": "array", "items": {"type": "integer"}}},
    ["vector1", "vector2"])
check(out["vector1"] == [3, 2, 1] and out["vector2"] == [1, 2, 3],
      "vector1/vector2 take bracket literals in stated order")

out = _one(
    "I need a ride from 2020 Addison Street, Berkeley, CA, USA, and I can "
    "wait up to 600 seconds for it.",
    "uber.ride",
    {"loc": "Addison Street, Berkeley", "type": "comfort", "time": 600},
    {"loc": {"type": "string", "description":
             "Street Address, City, State (abbr), Country"},
     "type": {"type": "string"}, "time": {"type": "integer"}},
    ["loc", "type", "time"])
check(out["loc"] == "2020 Addison Street, Berkeley, CA, USA",
      "a street-address slot keeps number, city, state and country")

out = _one(
    "Sure, here is the answer to the question:\n\n**Logistic regression is "
    "not present in the text.**",
    "answer.string",
    {"answer": "the question:\n\n**Logistic regression"},
    {"answer": {"type": "string"}},
    ["answer"])
check(out["answer"] == "Logistic regression is not present in the text.",
      "an answer slot takes the prose after the answer/question cue")

out = _one(
    "Hi, my name is Charlie. Remove the 'todo random' item from my todo list",
    "todo", {"content": "todo random"},
    {"type": {"type": "string", "enum": ["add", "delete", "update"],
              "description": "The action to perform."},
     "content": {"type": "string"}}, ["type", "content"])
check(out["type"] == "delete",
      "an action enum reads the verb the request uses")

out = _one(
    "I want a film with Duane Whitaker directed by Quentin Tarantino.",
    "Movies_3_FindMovies",
    {"directed_by": "Quentin Tarantino", "genre": "dontcare",
     "cast": "dontcare"},
    {"directed_by": {"type": "string", "description": "Director."},
     "genre": {"type": "string", "description": "Genre."},
     "cast": {"type": "string",
              "description": "Names of leading actors or actresses."}})
check(out["cast"] == "Duane Whitaker",
      "a cast slot takes the performer named after 'with'")

out = _one(
    "Search memory for when is shishir's birthday",
    "recall_memory_search", {"request_heartbeat": False},
    {"query": {"type": "string", "required": True,
               "description": "The search query."},
     "request_heartbeat": {"type": "boolean"}}, ["query"])
check(out["query"] == "when is shishir's birthday",
      "a missing required query slot takes the request without its command")


out = _one(
    "Find a museum in New York suitable for children.",
    "Travel_1_FindAttractions",
    {"location": "New York, NY", "good_for_kids": "dontcare"},
    {"location": {"type": "string"},
     "good_for_kids": {"type": "string", "enum": ["True", "False",
                                                  "dontcare"],
                       "default": "dontcare"}}, ["location"])
check(out["good_for_kids"] == "True",
      "a True/False string enum reads a suitability phrase")

out = _one(
    "Register a server: host 'http://plgah.ca', the database should be "
    "'finance_db', username 'pascal'.",
    "add_postgres_server",
    {"host": "http://plgah.ca", "database": "postgres",
     "username": "pascal"},
    {"host": {"type": "string"}, "database": {"type": "string",
                                               "default": "postgres"},
     "username": {"type": "string"}}, ["host", "username"])
check(out["database"] == "finance_db",
      "a quoted value named by its field cue replaces the field")

out = _one(
    "I'm planning a trip to Austin.",
    "Hotels_2_SearchHouse", {"where_to": "Austin"},
    {"where_to": {"type": "string", "description":
                  "Destination in the format of 'City, State'. State has "
                  "to be abbreviated."}}, ["where_to"])
check(out["where_to"] == "Austin, TX",
      "a city-only destination takes the state abbreviation the schema "
      "requires")

out = _one(
    "I like movies that have Pete Davidson as an actor.",
    "Movies_3_FindMovies",
    {"directed_by": "dontcare", "genre": "dontcare", "cast": "dontcare"},
    {"directed_by": {"type": "string", "default": "dontcare"},
     "genre": {"type": "string", "default": "dontcare"},
     "cast": {"type": "string", "default": "dontcare"}})
check(out["cast"] == "Pete Davidson",
      "a cast slot reads '<name> as an actor'")

out = _one(
    "Find some Hillbilly songs by Eric Church.",
    "Music_3_LookupMusic",
    {"artist": "Eric Church", "genre": "dontcare"},
    {"artist": {"type": "string"},
     "genre": {"type": "string", "default": "dontcare"}}, ["artist"])
check(out["genre"] == "Country",
      "a music genre synonym maps to the stated genre")

out = _one(
    "Are there any movies showing?",
    "Movies_1_GetTimesForMovie",
    {"movie_name": "Cartoon", "show_type": "5 30pm", "theater_name": "X"},
    {"movie_name": {"type": "string"},
     "show_type": {"type": "string", "enum": ["regular", "3D", "IMAX"],
                   "default": "regular"},
     "theater_name": {"type": "string", "default": "Any Theater"}},
    ["movie_name"])
check(out["show_type"] == "regular",
      "a non-member enum value falls back to the declared default")


# -- multi-turn safety opts -------------------------------------------------
fn2b = {"name": "calculate_area_under_curve",
        "parameters": {"type": "dict", "required": ["function"],
                       "properties": {
                           "function": {"type": "string"},
                           "method": {"type": "string"}}}}
call2b = {"calculate_area_under_curve":
          {"function": "x**2", "method": "value is"}}
out = R.reconcile_calls(
    "Calculate the area under y=x**2", [call2b],
    {"calculate_area_under_curve": (fn2b, {}, [])}, preserve_optional=True)
check(out[0]["calculate_area_under_curve"].get("method") == "value is",
      "preserve_optional keeps an optional argument the planner supplied")
out = R.reconcile_calls(
    "Calculate the area under y=x**2", [call2b],
    {"calculate_area_under_curve": (fn2b, {}, [])},
    skip_fields=("method",))
check(out[0]["calculate_area_under_curve"].get("method") == "value is",
      "skip_fields leaves a provenance-sensitive argument untouched")


out = _one(
    "I'm looking to relax this weekend and see an IMAX movie.",
    "Movies_1_FindMovies",
    {"location": "Berkeley, CA", "theater_name": "dontcare",
     "genre": "Sci-fi", "show_type": "imax"},
    {"location": {"type": "string"},
     "theater_name": {"type": "string", "default": "dontcare"},
     "genre": {"type": "string"}, "show_type": {"type": "string"}},
    ["location"])
check(out.get("theater_name") in (None, "dontcare"),
      "a default placeholder is not replaced by a stray entity")

out = _one(
    "Validate an email address 'example@domain.com' with custom domain "
    "validation using 'domain.com'.",
    "emailFormatValidator",
    {"email": "example@domain.com", "domain": "domain.com"},
    {"email": {"type": "String"},
     "domain": {"type": "String", "description":
                "An optional domain parameter. Default is an empty string, "
                "which means no custom validation."}}, ["email"])
check(out.get("domain") == "domain.com",
      "a prose 'empty string' default is not parsed as a literal default")


# -- call envelope preserved ------------------------------------------------
check(R.reconcile_calls("whatever", [{"unknown_tool": {"a": 1}}], {})
      == [{"unknown_tool": {"a": 1}}],
      "an unknown function call is left untouched")

print("ARGUMENT-RECONCILE-TEST-OK" if not fails else "FAILURES=%d" % fails)
sys.exit(1 if fails else 0)
