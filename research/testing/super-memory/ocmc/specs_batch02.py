"""Hand-written obligation specs, batch 2 (rows 5-9)."""

SPECS = [
    {  # 5 08f4fc43: days between Sunday mass and Ash Wednesday
        "index": 5,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Sunday mass event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Sunday mass at St\\. Mary's Church"}},
            {"id": "L2", "otype": "time", "demand": "mass date", "cost": 2,
             "check": {"op": "interval", "pattern": "Sunday mass at St\\. Mary's Church on January 2nd",
                       "lo": "2023-01-01", "hi": "2023-01-31"}},
            {"id": "L3", "otype": "entity", "demand": "Ash Wednesday service", "cost": 1,
             "check": {"op": "lookup", "pattern": "Ash Wednesday service at the cathedral"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "Sunday mass at St\\. Mary's Church on January 2nd",
                 "Ash Wednesday service at the cathedral on February 1st"], "eq": 30}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "Sunday mass at St\\. Mary's Church on January 2nd",
            "Ash Wednesday service at the cathedral on February 1st"]},
    },
    {  # 6 2c63a862: days to find a house after starting with Rachel
        "index": 6,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "agent engagement", "cost": 1,
             "check": {"op": "lookup", "pattern": "started working with her on 2/15"}},
            {"id": "L2", "otype": "time", "demand": "engagement date", "cost": 2,
             "check": {"op": "interval", "pattern": "started working with her on 2/15",
                       "lo": "2022-02-01", "hi": "2022-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "house found", "cost": 1,
             "check": {"op": "lookup", "pattern": "house that I really love on 3/1"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "started working with her on 2/15", "house that I really love on 3/1"], "eq": 14}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "started working with her on 2/15", "house that I really love on 3/1"]},
    },
    {  # 7 gpt4_385a5000: tomatoes or marigolds started first
        "index": 7,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "tomato seeds started", "cost": 1,
             "check": {"op": "lookup", "pattern": "tomatoes, peppers, and cucumbers"}},
            {"id": "L2", "otype": "time", "demand": "tomato start date", "cost": 2,
             "check": {"op": "interval", "pattern": "starting seeds indoors.{0,80}since February 20th",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "marigold seeds started", "cost": 1,
             "check": {"op": "lookup", "pattern": "marigold seeds that arrived"}},
            {"id": "L4", "otype": "time", "demand": "marigold start date", "cost": 2,
             "check": {"op": "interval", "pattern": "marigold seeds that arrived on March 3rd",
                       "lo": "2023-03-01", "hi": "2023-03-31"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "starting seeds indoors.{0,80}since February 20th",
             "date": "since (February 20th)", "label": "tomatoes"},
            {"pattern": "marigold seeds that arrived on March 3rd",
             "date": "arrived on (March 3rd)", "label": "marigolds"},
        ]},
    },
    {  # 8 2a1811e2: days between Holi and Sunday mass
        "index": 8,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Holi attendance", "cost": 1,
             "check": {"op": "lookup", "pattern": "Holi celebration at my local temple"}},
            {"id": "L2", "otype": "time", "demand": "Holi date", "cost": 2,
             "check": {"op": "interval", "pattern": "Holi celebration at my local temple on February 26th",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "Sunday mass event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Sunday mass at St\\. Mary's Church"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "Holi celebration at my local temple on February 26th",
                 "Sunday mass at St\\. Mary's Church on March 19th"], "eq": 21}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "Holi celebration at my local temple on February 26th",
            "Sunday mass at St\\. Mary's Church on March 19th"]},
    },
    {  # 9 bbf86515: days before Rack Fest since Turbocharged Tuesdays
        "index": 9,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Turbocharged Tuesdays event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Turbocharged Tuesdays"}},
            {"id": "L2", "otype": "time", "demand": "Turbocharged date", "cost": 2,
             "check": {"op": "interval", "pattern": "Turbocharged Tuesdays.{0,120}June 14th",
                       "lo": "2023-06-01", "hi": "2023-06-30"}},
            {"id": "L3", "otype": "entity", "demand": "Rack Fest event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Rack Fest"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "Turbocharged Tuesdays.{0,120}June 14th", "Rack Fest.{0,120}June 18th"], "eq": 4}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "Turbocharged Tuesdays.{0,120}June 14th", "Rack Fest.{0,120}June 18th"]},
    },
]
