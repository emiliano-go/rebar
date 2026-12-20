"""Hand-written obligation specs, batch 3 (rows 11-14)."""

SPECS = [
    {  # 11 gpt4_0b2f1d21: coffee maker purchase vs stand mixer malfunction
        "index": 11,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "coffee maker acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "coffee maker.{0,80}three weeks ago"}},
            {"id": "L2", "otype": "time", "demand": "coffee maker date", "cost": 2,
             "check": {"op": "interval", "pattern": "coffee maker.{0,80}three weeks ago",
                       "date_regex": "(three weeks ago)", "lo": "2023-04-20", "hi": "2023-05-10"}},
            {"id": "L3", "otype": "entity", "demand": "stand mixer malfunction", "cost": 1,
             "check": {"op": "lookup", "pattern": "stand mixer.{0,140}(repair|breaks down)"}},
            {"id": "L4", "otype": "time", "demand": "mixer malfunction date", "cost": 2,
             "check": {"op": "interval", "pattern": "stand mixer.{0,140}last month",
                       "date_regex": "(last month)", "lo": "2023-04-01", "hi": "2023-04-30"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "coffee maker.{0,80}three weeks ago", "date": "(three weeks ago)",
             "label": "the purchase of the coffee maker"},
            {"pattern": "stand mixer.{0,140}last month", "date": "(last month)",
             "label": "the malfunction of the stand mixer"},
        ]},
    },
    {  # 12 f0853d11: days between Walk for Hunger and Coastal Cleanup
        "index": 12,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "Walk for Hunger event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Walk for Hunger"}},
            {"id": "L2", "otype": "time", "demand": "walk date", "cost": 2,
             "check": {"op": "interval", "pattern": "Walk for Hunger.{0,80}February 21st",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "Coastal Cleanup event", "cost": 1,
             "check": {"op": "lookup", "pattern": "Coastal Cleanup event"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "Walk for Hunger.{0,80}February 21st",
                 "Coastal Cleanup event on March 7th"], "eq": 14}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "Walk for Hunger.{0,80}February 21st",
            "Coastal Cleanup event on March 7th"]},
    },
    {  # 13 gpt4_6ed717ea: dog bed for Max vs training pads for Luna
        "index": 13,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "training pads acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "training pads.{0,120}(got|about a month ago)"}},
            {"id": "L2", "otype": "time", "demand": "training pads date", "cost": 2,
             "check": {"op": "interval", "pattern": "training pads.{0,120}about a month ago",
                       "date_regex": "(about a month ago)", "lo": "2023-04-10", "hi": "2023-05-01"}},
            {"id": "L3", "otype": "entity", "demand": "dog bed acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "dog bed.{0,120}three weeks ago"}},
            {"id": "L4", "otype": "time", "demand": "dog bed date", "cost": 2,
             "check": {"op": "interval", "pattern": "dog bed.{0,120}three weeks ago",
                       "date_regex": "(three weeks ago)", "lo": "2023-04-20", "hi": "2023-05-10"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "training pads.{0,120}about a month ago", "date": "(about a month ago)",
             "label": "the training pads for Luna"},
            {"pattern": "dog bed.{0,120}three weeks ago", "date": "(three weeks ago)",
             "label": "the dog bed for Max"},
        ]},
    },
    {  # 14 gpt4_70e84552: fence vs goats' hooves; hoof date is not in the record
        "index": 14,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "fence repaired", "cost": 1,
             "check": {"op": "lookup", "pattern": "fixed that broken fence"}},
            {"id": "L2", "otype": "entity", "demand": "hooves trimmed", "cost": 1,
             "check": {"op": "lookup", "pattern": "goat's hoove trimming"}},
            {"id": "L3", "otype": "time", "demand": "fence date", "cost": 2,
             "check": {"op": "interval", "pattern": "fixed that broken fence",
                       "use_base": True, "lo": "2023-05-22", "hi": "2023-05-22"}},
            {"id": "L4", "otype": "time", "demand": "hoof-trim date", "cost": 2,
             "check": {"op": "interval", "pattern": "goat's hoove trimming.{0,120}",
                       "lo": "2023-01-01", "hi": "2023-05-22"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "fixed that broken fence", "label": "fixing the fence"},
            {"pattern": "goat's hoove trimming", "label": "trimming the goats' hooves"},
        ]},
    },
]
