"""Hand-written obligation specs, batch 7 (knowledge-update rows 122-126)."""

SPECS = [
    {  # 122 6a1eabeb: personal best 5K, updated 27:12 -> 25:50
        "index": 122,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest 5K time", "cost": 1,
             "check": {"op": "lookup", "pattern": "personal best time of 25:50"}},
            {"id": "L2", "otype": "admissibility", "demand": "25:50 is the latest value", "cost": 2,
             "check": {"op": "admissible", "pattern": "personal best( time)?( of| in)? ?(\\d+:\\d+)",
                       "value": "(\\d+:\\d+)", "expected": "25:50"}},
        ],
        "answer": {"op": "latest_value", "pattern": "personal best( time)?( of| in)? ?(\\d+:\\d+)",
                   "value": "(\\d+:\\d+)"},
    },
    {  # 123 6aeb4375: Korean restaurants tried, 3 -> 4
        "index": 123,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest restaurant count", "cost": 1,
             "check": {"op": "lookup", "pattern": "tried four different ones"}},
            {"id": "L2", "otype": "admissibility", "demand": "four is the latest count", "cost": 2,
             "check": {"op": "admissible", "pattern": "tried (three|four) different ones",
                       "value": "(three|four)", "expected": "four"}},
        ],
        "answer": {"op": "latest_value", "pattern": "tried (three|four) different ones",
                   "value": "(three|four)"},
    },
    {  # 124 830ce83f: Rachel's relocation, Chicago -> suburbs
        "index": 124,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "latest Rachel location", "cost": 1,
             "check": {"op": "lookup", "pattern": "moved back to the suburbs"}},
            {"id": "L2", "otype": "admissibility", "demand": "suburbs supersedes Chicago", "cost": 2,
             "check": {"op": "admissible", "pattern": "Rachel.{0,100}(Chicago|suburbs)",
                       "value": "(Chicago|suburbs)", "expected": "suburbs"}},
        ],
        "answer": {"op": "latest_value", "pattern": "Rachel.{0,100}(Chicago|suburbs)",
                   "value": "(Chicago|suburbs)"},
    },
    {  # 125 852ce960: Wells Fargo pre-approval amount
        "index": 125,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "pre-approved amount", "cost": 1,
             "check": {"op": "lookup", "pattern": "pre-approved for \\$350,000 from Wells Fargo"}},
            {"id": "L2", "otype": "authority", "demand": "amount from the lender record", "cost": 1,
             "check": {"op": "authority", "pattern": "pre-approved for \\$350,000 from Wells Fargo",
                       "as_of": "2023-12-09"}},
        ],
        "answer": {"op": "value_of", "pattern": "pre-approved for",
                   "value": "pre-approved for \\$([\\d,]+)"},
    },
    {  # 126 945e3d21: yoga frequency for anxiety
        "index": 126,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "yoga frequency", "cost": 1,
             "check": {"op": "lookup", "pattern": "yoga twice a week"}},
            {"id": "L2", "otype": "authority", "demand": "frequency is a stated routine", "cost": 1,
             "check": {"op": "authority", "pattern": "yoga twice a week", "as_of": "2023-12-25"}},
        ],
        "answer": {"op": "value_of", "pattern": "doing yoga",
                   "value": "doing yoga (twice a week)"},
    },
]
