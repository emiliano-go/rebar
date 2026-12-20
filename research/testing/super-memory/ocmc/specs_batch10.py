"""Hand-written obligation specs, batch 10 (single-session rows 230-310)."""

SPECS = [
    {  # 230 7161e7e2: Admon's Sunday shift
        "index": 230,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Sunday row for Admon", "cost": 2,
             "check": {"op": "lookup", "pattern": "\\| Sunday \\| Admon \\|"}},
            {"id": "L2", "otype": "authority", "demand": "prior chat record", "cost": 1,
             "check": {"op": "authority", "pattern": "Shift Rotation Sheet for GM Social Media Agents",
                       "as_of": "2023-05-26"}},
        ],
        "answer": {"op": "value_of", "pattern": "8 am - 4 pm",
                   "value": "(8 am - 4 pm)"},
    },
    {  # 231 c4f10528: restaurant in Cihampelas Walk
        "index": 231,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "restaurant named", "cost": 1,
             "check": {"op": "lookup", "pattern": "Miss Bee Providore"}},
            {"id": "L2", "otype": "attribute", "demand": "Nasi Goreng served", "cost": 1,
             "check": {"op": "lookup", "pattern": "Miss Bee's Nasi Goreng"}},
        ],
        "answer": {"op": "value_of", "pattern": "try out",
                   "value": "(Miss Bee Providore)"},
    },
    {  # 232 89527b6b: Plesiosaur color
        "index": 232,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Plesiosaur image", "cost": 1,
             "check": {"op": "lookup", "pattern": "Chapter 3: The Swimming Plesiosaur"}},
            {"id": "L2", "otype": "attribute", "demand": "scaly body color", "cost": 1,
             "check": {"op": "lookup", "pattern": "blue scaly body"}},
        ],
        "answer": {"op": "value_of", "pattern": "Plesiosaur has a",
                   "value": "(blue) scaly body"},
    },
    {  # 294 58ef2f1c: animal shelter fundraising dinner
        "index": 294,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "event named", "cost": 1,
             "check": {"op": "lookup", "pattern": "Love is in the Air"}},
            {"id": "L2", "otype": "time", "demand": "event date", "cost": 2,
             "check": {"op": "interval", "pattern": "Love is in the Air.{0,160}(February|Valentine's Day)",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
        ],
        "answer": {"op": "value_of", "pattern": "volunteered at back on",
                   "value": "(Valentine's Day)"},
    },
    {  # 300 726462e0: first-purchase discount
        "index": 300,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "discount value", "cost": 1,
             "check": {"op": "lookup", "pattern": "10% discou"}},
            {"id": "L2", "otype": "authority", "demand": "first purchase statement", "cost": 1,
             "check": {"op": "authority", "pattern": "first purchases.{0,120}10% discou",
                       "as_of": "2023-05-30"}},
        ],
        "answer": {"op": "value_of", "pattern": "getting a",
                   "value": "(10%) discou"},
    },
    {  # 310 21436231: largemouth bass count
        "index": 310,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "attribute", "demand": "bass count", "cost": 1,
             "check": {"op": "lookup", "pattern": "caught 12 largemouth"}},
            {"id": "L2", "otype": "authority", "demand": "first-hand trip report", "cost": 1,
             "check": {"op": "authority", "pattern": "fishing trip to Lake Michigan",
                       "as_of": "2023-05-23"}},
        ],
        "answer": {"op": "value_of", "pattern": "caught",
                   "value": "caught (12) largemouth"},
    },
]
