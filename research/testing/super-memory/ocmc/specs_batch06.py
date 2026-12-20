"""Hand-written obligation specs, batch 6 (rows 72-75)."""

SPECS = [
    {  # 72 6cb6f249: total social media break days
        "index": 72,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "week-long break", "cost": 1, "value": 7,
             "check": {"op": "lookup", "pattern": "week-long break"}},
            {"id": "L2", "otype": "attribute", "demand": "10-day break", "cost": 1, "value": 10,
             "check": {"op": "lookup", "pattern": "10-day break"}},
        ],
        "answer": {"op": "sum_leaf_values", "leaves": ["L1", "L2"]},
    },
    {  # 73 46a3abf7: current tanks including the friend's kid's
        "index": 73,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "20-gallon community tank", "cost": 1,
             "check": {"op": "lookup", "pattern": "20-gallon community tank"}},
            {"id": "L2", "otype": "entity", "demand": "5-gallon tank", "cost": 1,
             "check": {"op": "lookup", "pattern": "5-gallon tank"}},
            {"id": "L3", "otype": "entity", "demand": "1-gallon kid tank", "cost": 1,
             "check": {"op": "lookup", "pattern": "1-gallon tank that I set up for a friend's kid"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2", "L3"]},
    },
    {  # 74 36b9f61e: luxury spend in the past few months
        "index": 74,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "evening gown price", "cost": 1, "value": 800,
             "check": {"op": "lookup", "pattern": "luxury evening gown.{0,120}\\$800"}},
            {"id": "L2", "otype": "attribute", "demand": "Gucci handbag price", "cost": 1, "value": 1200,
             "check": {"op": "lookup", "pattern": "Gucci for \\$1,200"}},
            {"id": "L3", "otype": "aggregate", "demand": "total luxury spend", "cost": 3,
             "check": {"op": "aggregate", "filter": "(luxury evening gown|designer handbag)",
                       "number": "\\$([\\d,]+)", "agg": "sum", "expected": 2000}},
        ],
        "answer": {"op": "sum", "leaf": "L3"},
    },
    {  # 75 28dc39ac: total hours playing games
        "index": 75,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
            {"leaf": "L5"}, {"leaf": "L6"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "AC Odyssey hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "70 hours playing Assassin's Creed Odyssey"}},
            {"id": "L2", "otype": "entity", "demand": "TLOU2 normal hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "took me 25 hours to complete"}},
            {"id": "L3", "otype": "entity", "demand": "TLOU2 hard hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "took me 30 hours to finish"}},
            {"id": "L4", "otype": "entity", "demand": "Hyper Light Drifter hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "Hyper Light Drifter, which took me 5 hours"}},
            {"id": "L5", "otype": "entity", "demand": "Celeste hours", "cost": 1,
             "check": {"op": "lookup", "pattern": "Celeste, which took me 10 hours"}},
            {"id": "L6", "otype": "aggregate", "demand": "total game hours", "cost": 3,
             "check": {"op": "aggregate",
                       "filter": "(Assassin's Creed Odyssey|Last of Us Part II|Hyper Light Drifter|Celeste).{0,80}hours",
                       "number": "(\\d+) hours", "agg": "sum", "expected": 140}},
        ],
        "answer": {"op": "sum", "leaf": "L6"},
    },
]
