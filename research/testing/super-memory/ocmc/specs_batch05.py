"""Hand-written obligation specs, batch 5 (rows 65-70)."""

SPECS = [
    {  # 65 3a704032: plants acquired in the last month
        "index": 65,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "peace lily acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "peace lily.{0,80}two weeks ago"}},
            {"id": "L2", "otype": "entity", "demand": "succulent acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "succulent.{0,80}two weeks ago"}},
            {"id": "L3", "otype": "entity", "demand": "snake plant acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "snake plant.{0,80}from my sister last month"}},
            {"id": "L4", "otype": "time", "demand": "snake plant within last month", "cost": 2,
             "check": {"op": "interval", "pattern": "snake plant.{0,80}from my sister last month",
                       "date_regex": "(last month)", "lo": "2023-04-01", "hi": "2023-05-28"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2", "L3"]},
    },
    {  # 66 gpt4_d84a3211: total bike-related spend
        "index": 66,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "bike lights cost", "cost": 1, "value": 40,
             "check": {"op": "lookup", "pattern": "bike lights installed, which were \\$40"}},
            {"id": "L2", "otype": "attribute", "demand": "chain replacement cost", "cost": 1, "value": 25,
             "check": {"op": "lookup", "pattern": "replace the chain.{0,120}\\$25"}},
            {"id": "L3", "otype": "attribute", "demand": "helmet cost", "cost": 1, "value": 120,
             "check": {"op": "lookup", "pattern": "Bell Zephyr helmet for \\$120"}},
        ],
        "answer": {"op": "sum_leaf_values", "leaves": ["L1", "L2", "L3"]},
    },
    {  # 67 aae3761f: driving hours to three road-trip destinations
        "index": 67,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "Outer Banks hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "Outer Banks in North Carolina.{0,60}four hours"}},
            {"id": "L2", "otype": "attribute", "demand": "Washington D.C. hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "drove for six hours to Washington D\\.C\\."}},
            {"id": "L3", "otype": "attribute", "demand": "Tennessee hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "Tennessee - I drove for five hours"}},
            {"id": "L4", "otype": "aggregate", "demand": "total hours", "cost": 3,
             "check": {"op": "aggregate",
                       "filter": "(Outer Banks in North Carolina - it only took|drove for six hours to Washington|Tennessee - I drove for)",
                       "number": "(four|six|five)\\s+hours", "agg": "sum", "expected": 15}},
        ],
        "answer": {"op": "sum", "leaf": "L4"},
    },
    {  # 69 dd2973ad: bedtime the day before the doctor appointment
        "index": 69,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "doctor appointment", "cost": 1,
             "check": {"op": "lookup", "pattern": "doctor's appointment at 10 AM last Thursday"}},
            {"id": "L2", "otype": "entity", "demand": "bedtime record", "cost": 1,
             "check": {"op": "lookup", "pattern": "didn't get to bed until 2 AM last Wednesday"}},
            {"id": "L3", "otype": "admissibility", "demand": "bedtime is the day before", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "didn't get to bed until 2 AM last Wednesday",
                 "doctor's appointment at 10 AM last Thursday"], "eq": 1}},
        ],
        "answer": {"op": "value_of", "pattern": "didn't get to bed until",
                   "value": "didn't get to bed until (2 AM)"},
    },
    {  # 70 c4a1ceb8: distinct citrus fruits in cocktail recipes
        "index": 70,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "orange used", "cost": 1,
             "check": {"op": "lookup", "pattern": "orange (peels|bitters|juice|slices)"}},
            {"id": "L2", "otype": "entity", "demand": "lemon used", "cost": 1,
             "check": {"op": "lookup", "pattern": "lemon (juice|slices|wheel|twist)"}},
            {"id": "L3", "otype": "entity", "demand": "lime used", "cost": 1,
             "check": {"op": "lookup", "pattern": "lime (juice|wheel)"}},
            {"id": "L4", "otype": "absence", "demand": "no other citrus used", "cost": 1,
             "check": {"op": "absence", "role": "user", "pattern": "grapefruit (juice|slices|wedge|twist)"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2", "L3"]},
    },
]
