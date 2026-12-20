"""Hand-written obligation specs, batch 8 (knowledge-update rows 127-133)."""

SPECS = [
    {  # 127 d7c942c3: does mom use the same grocery list method
        "index": 127,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "mom adopted the app", "cost": 1,
             "check": {"op": "lookup", "pattern": "mom is actually using the same grocery list app"}},
            {"id": "L2", "otype": "admissibility", "demand": "latest statement about mom", "cost": 2,
             "check": {"op": "admissible", "pattern": "mom.{0,80}(trying to get|using the same)",
                       "value": "(using the same|trying to get)", "expected": "using the same"}},
        ],
        "answer": {"op": "affirm"},
    },
    {  # 128 71315a70: hours on the abstract ocean sculpture
        "index": 128,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "already spent 10-12 hours"}},
            {"id": "L2", "otype": "admissibility", "demand": "10-12 supersedes 5-6", "cost": 2,
             "check": {"op": "admissible", "pattern": "(spent|spending).{0,40}(5-6|10-12) hours",
                       "value": "(5-6|10-12)", "expected": "10-12"}},
        ],
        "answer": {"op": "latest_value", "pattern": "(spent|spending).{0,40}(5-6|10-12) hours",
                   "value": "(5-6|10-12)"},
    },
    {  # 130 ce6d2d27: cocktail-making class day
        "index": 130,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "class day", "cost": 1,
             "check": {"op": "lookup", "pattern": "cocktail-making class on Fridays"}},
            {"id": "L2", "otype": "authority", "demand": "class day is the stated schedule", "cost": 1,
             "check": {"op": "authority", "pattern": "cocktail-making class on Fridays",
                       "as_of": "2023-07-12"}},
        ],
        "answer": {"op": "value_of", "pattern": "cocktail-making class on",
                   "value": "(Fridays?)"},
    },
    {  # 131 9ea5eabc: most recent family trip
        "index": 131,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest family trip", "cost": 1,
             "check": {"op": "lookup", "pattern": "went there as a family last month"}},
            {"id": "L2", "otype": "admissibility", "demand": "Paris supersedes Hawaii", "cost": 2,
             "check": {"op": "admissible", "pattern": "family trip to (Hawaii|Paris)|family last month",
                       "value": "(Hawaii|Paris)", "expected": "Paris"}},
        ],
        "answer": {"op": "latest_value", "pattern": "family trip to (Hawaii|Paris)|going to (Paris)",
                   "value": "(Hawaii|Paris)"},
    },
    {  # 133 a1eacc2a: short stories written since writing regularly
        "index": 133,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest story count", "cost": 1,
             "check": {"op": "lookup", "pattern": "managed to complete 7"}},
            {"id": "L2", "otype": "admissibility", "demand": "7 supersedes 4", "cost": 2,
             "check": {"op": "admissible", "pattern": "(written four|complete 7)",
                       "value": "(four|7)", "expected": "7"}},
        ],
        "answer": {"op": "latest_value", "pattern": "(written four|complete 7)",
                   "value": "(four|7)"},
    },
]
