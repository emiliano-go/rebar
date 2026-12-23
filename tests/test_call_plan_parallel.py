"""Parallel-request planning: itemization and argument-set rebuild.

The pure half of the BFCL parallel lever: a repeated request is cut into its
items and each argument's stated list is read from its own evidence, so the N
tuples can be zipped back instead of trusting one fan-out.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core_py"))

from core_py.call_plan import (  # noqa: E402
    _anchored_items, anchor_words, rebuild_call_sets, value_kinds)


def call(name, **args):
    return {name: args}


def test_rebuild_pairs_figures_by_unit():
    query = ("Calculate the body mass index for a person who is 6 feet tall "
             "and weighs 80 kg, also for a person who is 5.6 feet and weighs "
             "60 kg.")
    calls = [call("calculate_bmi", height=6, weight=80),
             call("calculate_bmi", height=5.6, weight=80),
             call("calculate_bmi", height=60, weight=80)]
    got = rebuild_call_sets(
        calls, query, ["height", "weight"],
        meta={"height": "The height of the person in feet.",
              "weight": "The weight of the person in kilograms."},
        types={"height": "float", "weight": "integer"})
    assert got == [call("calculate_bmi", height=6, weight=80),
                   call("calculate_bmi", height=5.6, weight=60)]


def test_rebuild_reads_typed_places():
    query = ("Calculate the amount of sales tax on a purchase amount of "
             "$30.45 in Chicago, Illinois, $52.33 in Sacramento, California "
             "and $11.23 in Portland, Oregon.")
    typed = [
        {"kind": "place_city", "value": "Chicago", "start": 80, "end": 87},
        {"kind": "place_state", "value": "Illinois", "start": 89, "end": 97},
        {"kind": "place_city", "value": "Sacramento", "start": 109, "end": 119},
        {"kind": "place_state", "value": "California", "start": 121, "end": 131},
        {"kind": "place_city", "value": "Portland", "start": 146, "end": 154},
        {"kind": "place_state", "value": "Oregon", "start": 156, "end": 162},
    ]
    calls = [call("calculate_sales_tax", purchase_amount=30.45),
             call("calculate_sales_tax", purchase_amount=52.33),
             call("calculate_sales_tax", purchase_amount=11.23)]
    got = rebuild_call_sets(
        calls, query, ["purchase_amount", "city", "state"], typed=typed,
        meta={"purchase_amount": "The purchase amount.",
              "city": "The city where the purchase is made.",
              "state": "The state where the purchase is made."},
        types={"purchase_amount": "float", "city": "string",
               "state": "string"})
    assert [c["calculate_sales_tax"]["city"] for c in got] == [
        "Chicago", "Sacramento", "Portland"]
    assert [c["calculate_sales_tax"]["state"] for c in got] == [
        "Illinois", "California", "Oregon"]


def test_rebuild_reads_anchored_names():
    query = ("Get the protein sequence of human HbA1c, normal hemoglobin, "
             "and rat hemoglobin and their 3D models")
    calls = [call("protein_info.get_sequence_and_3D",
                  protein_name="Get", model_3d=True)]
    got = rebuild_call_sets(
        calls, query, ["protein_name", "model_3d"],
        meta={"protein_name": "The name of the protein.",
              "model_3d": "Set true to get 3D model of the protein."},
        types={"protein_name": "string", "model_3d": "boolean"})
    assert [c["protein_info.get_sequence_and_3D"]["protein_name"]
            for c in got] == ["human HbA1c", "normal hemoglobin",
                              "rat hemoglobin"]
    assert all(c["protein_info.get_sequence_and_3D"]["model_3d"] is True
               for c in got)


def test_rebuild_reads_enums_and_scales_percent():
    query = ("Can you give me 95% confidence interval for a sample mean with "
             "standard deviation of 10, sample size of 50 and sample mean of "
             "25? And can you do the same but for a sample size of 150 "
             "instead?")
    calls = [call("confidence_interval.calculate",
                  sample_std_dev=10, sample_size=50, sample_mean=25,
                  confidence_level=0.9),
             call("confidence_interval.calculate",
                  sample_std_dev=10, sample_size=150, sample_mean=25,
                  confidence_level=0.9)]
    got = rebuild_call_sets(
        calls, query,
        ["sample_std_dev", "sample_size", "sample_mean", "confidence_level"],
        meta={"sample_std_dev": "The standard deviation of the sample.",
              "sample_size": "The size of the sample.",
              "sample_mean": "The mean of the sample.",
              "confidence_level": "The confidence level."},
        types={"sample_std_dev": "number", "sample_size": "integer",
               "sample_mean": "number", "confidence_level": "number"})
    assert [c["confidence_interval.calculate"]["sample_size"]
            for c in got] == [50, 150]
    assert all(c["confidence_interval.calculate"]["confidence_level"] == 0.95
               for c in got)


def test_rebuild_leaves_a_correct_set_alone():
    query = "Compute the Pythagorean Theorem of two side lengths: 3 and 4, 5 and 12."
    calls = [call("math.pythagoras", a=3, b=4),
             call("math.pythagoras", a=5, b=12)]
    got = rebuild_call_sets(calls, query, ["a", "b"], types={"a": "integer",
                                                           "b": "integer"})
    assert got == calls


def test_rebuild_wraps_array_items():
    query = ("Find two movie theatres near San Diego with availability for "
             "Tenet at 5 pm and No Time To Die at 7:30 pm.")
    typed = [
        {"kind": "place", "value": "San Diego", "start": 29, "end": 38},
        {"kind": "title", "value": "Tenet", "start": 61, "end": 66},
        {"kind": "temporal", "value": "5 pm", "start": 70, "end": 74},
        {"kind": "title", "value": "No Time To Die", "start": 79, "end": 93},
        {"kind": "temporal", "value": "7:30 pm", "start": 97, "end": 104},
    ]
    calls = [call("find_movie_showing", location="To Die", movie=["Tenet"],
                  time=5),
             call("find_movie_showing", location="To Die", movie=["Tenet"],
                  time=7)]
    got = rebuild_call_sets(
        calls, query, ["location", "movie", "time"], typed=typed,
        meta={"location": "The city and state, e.g. San Diego, CA",
              "movie": "Preferred movie to watch.", "time": ""},
        types={"location": "string", "movie": "array", "time": "array"})
    assert [c["find_movie_showing"]["movie"] for c in got] == [
        ["Tenet"], ["No Time To Die"]]
    assert [c["find_movie_showing"]["time"] for c in got] == [
        ["5 pm"], ["7:30 pm"]]


def test_value_kinds_reads_the_argument_name():
    assert value_kinds("state", "string")[0] == "place_state"
    assert value_kinds("purchase_amount", "float")[0] == "money"
    assert "number" in value_kinds("years", "integer")


def test_anchored_items_stops_at_the_next_context():
    items = _anchored_items(
        "Play songs from the artists Taylor Swift and Maroon 5, with a play "
        "time of 20 minutes and 15 minutes respectively, on Spotify.",
        anchor_words("artist", "The artist of the songs."))
    assert items == ["Taylor Swift", "Maroon 5"]


def test_occurrence_groups_do_not_merge_by_a_field_label():
    from core_py.call_plan import occurrence_groups
    groups = occurrence_groups(
        "a short term gain of $15000, long term gain of $25000")
    # "long" after the first figure is the next argument's label, not a unit
    assert all(g["unit"] != "long" for g in groups)


def test_rebuild_repeats_a_named_argument():
    query = ("Find cases in 'New York' and from 'San Francisco', filed in "
             "year 2021.")
    typed = [
        {"kind": "place", "value": "New York", "start": 18, "end": 26},
        {"kind": "place", "value": "San Francisco", "start": 41, "end": 54},
    ]
    calls = [call("search_cases", location="New York", year=2021)]
    got = rebuild_call_sets(
        calls, query, ["location", "year"], typed=typed,
        meta={"location": "The city where the court is located",
              "year": "Year the case was filed"},
        types={"location": "string", "year": "integer"}, repeat=True)
    assert [c["search_cases"]["location"] for c in got] == [
        "New York", "San Francisco"]
    assert all(c["search_cases"]["year"] == 2021 for c in got)


def test_rebuild_reads_values_enumerated_by_the_description():
    query = ("What are the length and the width of a rectangle which has a "
             "perimeter of 14 and area of 15.")
    calls = [call("get_rectangle_property", perimeter=14, area=15,
                  tolerance=0.1)]
    got = rebuild_call_sets(
        calls, query, ["perimeter", "area", "property", "tolerance"],
        meta={"property": "Specific property required. It can be length, "
                          "width or diagonal.",
              "perimeter": "Perimeter of the rectangle.",
              "area": "Area of the rectangle.",
              "tolerance": "Allowed error for calculations."},
        types={"perimeter": "integer", "area": "integer",
               "property": "string", "tolerance": "float"})
    assert [c["get_rectangle_property"]["property"] for c in got] == [
        "length", "width"]
