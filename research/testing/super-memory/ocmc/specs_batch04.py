"""Hand-written obligation specs, batch 4 (rows 60-64)."""

SPECS = [
    {  # 60 0a995998: items of clothing to pick up or return
        "index": 60,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "blazer at dry cleaner", "cost": 1,
             "check": {"op": "lookup", "pattern": "dry cleaning for the navy blue blazer"}},
            {"id": "L2", "otype": "entity", "demand": "boots at Zara", "cost": 1,
             "check": {"op": "lookup", "pattern": "return some boots to Zara"}},
            {"id": "L3", "otype": "absence", "demand": "no other store pickup/return",
             "cost": 1, "check": {"op": "absence",
                                  "pattern": "(pick up|return|exchange).{0,60}(jeans|shirt|dress|sweater|scarf|gloves|yoga pants|sundress)"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2"]},
    },
    {  # 61 6d550036: projects led or currently leading
        "index": 61,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "solo Data Mining project", "cost": 1,
             "check": {"op": "lookup", "pattern": "solo project for my Data Mining class"}},
            {"id": "L2", "otype": "entity", "demand": "customer-data project", "cost": 1,
             "check": {"op": "lookup", "pattern": "working on a project that involves analyzing customer data"}},
            {"id": "L3", "otype": "entity", "demand": "influencer research project", "cost": 1,
             "check": {"op": "lookup", "pattern": "research on the effects of social media influencers"}},
            {"id": "L4", "otype": "absence", "demand": "no other led project", "cost": 1,
             "check": {"op": "absence", "pattern": "(led|leading) (a|the|my) .{0,40}project"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2", "L3"]},
    },
    {  # 62 gpt4_59c863d7: model kits worked on or bought
        "index": 62,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"}, {"leaf": "L5"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "F-15 kit", "cost": 1,
             "check": {"op": "lookup", "pattern": "Revell F-15 Eagle kit"}},
            {"id": "L2", "otype": "entity", "demand": "B-29 kit", "cost": 1,
             "check": {"op": "lookup", "pattern": "B-29 bomber"}},
            {"id": "L3", "otype": "entity", "demand": "Spitfire kit", "cost": 1,
             "check": {"op": "lookup", "pattern": "Tamiya 1/48 scale Spitfire Mk\\.V"}},
            {"id": "L4", "otype": "entity", "demand": "Tiger I kit", "cost": 1,
             "check": {"op": "lookup", "pattern": "1/16 scale German Tiger I tank"}},
            {"id": "L5", "otype": "entity", "demand": "'69 Camaro kit", "cost": 1,
             "check": {"op": "lookup", "pattern": "1/24 scale '69 Camaro"}},
        ],
        "answer": {"op": "count_leaves", "leaves": ["L1", "L2", "L3", "L4", "L5"]},
    },
    {  # 63 b5ef892d: camping days in the US this year
        "index": 63,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Big Sur camping", "cost": 1,
             "check": {"op": "lookup", "pattern": "3-day solo camping trip to Big Sur"}},
            {"id": "L2", "otype": "entity", "demand": "Utah road trip", "cost": 1,
             "check": {"op": "lookup", "pattern": "7-day family road trip"}},
            {"id": "L3", "otype": "entity", "demand": "Yellowstone camping", "cost": 1,
             "check": {"op": "lookup", "pattern": "5-day camping trip to Yellowstone"}},
            {"id": "L4", "otype": "aggregate", "demand": "total US camping days", "cost": 3,
             "check": {"op": "aggregate", "filter": "(camping trip|family road trip)",
                       "number": "(\\d+)-day", "agg": "sum", "expected": 15}},
        ],
        "answer": {"op": "sum", "leaf": "L4"},
    },
    {  # 64 e831120c: weeks for MCU and Star Wars marathons
        "index": 64,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "MCU marathon", "cost": 1,
             "check": {"op": "lookup", "pattern": "22 Marvel Cinematic Universe movies in two weeks"}},
            {"id": "L2", "otype": "entity", "demand": "Star Wars marathon", "cost": 1,
             "check": {"op": "lookup", "pattern": "Star Wars marathon.{0,80}week and a half"}},
            {"id": "L3", "otype": "aggregate", "demand": "total weeks", "cost": 3,
             "check": {"op": "aggregate", "filter": "(movie binges|watched all the main films)",
                       "number": "(two|a)\\s+weeks?", "agg": "sum", "expected": 3.5}},
        ],
        "answer": {"op": "sum", "leaf": "L3"},
    },
]
