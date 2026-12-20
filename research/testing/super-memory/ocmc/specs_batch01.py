"""Hand-written obligation specs, batch 1 (rows 0-4).

Written from the question and the evidence documents only; the gold answer is
not consulted.  Each leaf: id, otype, demand, cost, check.  Costs are the check
costs of the mechanism: lookup/absence/authority 1, count/interval/admissible/
preference/delta 2, aggregate 3, judge-equivalence 4.
"""

SPECS = [
    {  # 0 gpt4_2655b836: first car issue after the first service
        "index": 0,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"},
            {"op": "AND", "children": [{"leaf": "L3"}, {"leaf": "L4"}]},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "car service event", "cost": 1,
             "check": {"op": "lookup", "pattern": "serviced for the first time"}},
            {"id": "L2", "otype": "time", "demand": "service date", "cost": 2,
             "check": {"op": "interval", "pattern": "serviced for the first time on March 15",
                       "lo": "2023-03-01", "hi": "2023-03-31"}},
            {"id": "L3", "otype": "attribute", "demand": "issue entity", "cost": 1,
             "check": {"op": "lookup", "pattern": "GPS system"}},
            {"id": "L4", "otype": "time", "demand": "issue after service", "cost": 2,
             "check": {"op": "interval", "pattern": "GPS system on 3/22",
                       "lo": "2023-03-16", "hi": "2023-04-30"}},
        ],
        "answer": {"op": "value_of", "pattern": "issue with my car's GPS",
                   "value": "(GPS[^,.]*)"},
    },
    {  # 1 gpt4_2487a7cb: which event first, workshop or webinar
        "index": 1,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "workshop attended", "cost": 1,
             "check": {"op": "lookup", "pattern": "Effective Time Management"}},
            {"id": "L2", "otype": "entity", "demand": "webinar attended", "cost": 1,
             "check": {"op": "lookup", "pattern": "Data Analysis using Python"}},
            {"id": "L3", "otype": "time", "demand": "webinar date", "cost": 2,
             "check": {"op": "interval", "pattern": "Data Analysis using Python.{0,140}two months ago",
                       "lo": "2023-02-01", "hi": "2023-04-30"}},
            {"id": "L4", "otype": "time", "demand": "workshop date", "cost": 2,
             "check": {"op": "interval", "pattern": "Effective Time Management.{0,140}last Saturday",
                       "lo": "2023-05-20", "hi": "2023-05-28"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "Effective Time Management", "label": "Effective Time Management"},
            {"pattern": "Data Analysis using Python", "label": "Data Analysis using Python"},
        ]},
    },
    {  # 2 gpt4_76048e76: bike or car first in February
        "index": 2,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "bike repair event", "cost": 1,
             "check": {"op": "lookup", "pattern": "gears were acting up"}},
            {"id": "L2", "otype": "time", "demand": "bike repair in February", "cost": 2,
             "check": {"op": "interval", "pattern": "bike.{0,100}mid-February",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "car care event", "cost": 1,
             "check": {"op": "lookup", "pattern": "washed my current Corolla"}},
            {"id": "L4", "otype": "time", "demand": "car wash date", "cost": 2,
             "check": {"op": "interval", "pattern": "washed my current Corolla on Monday, February 27th",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "bike.{0,100}mid-February", "label": "bike"},
            {"pattern": "washed my current Corolla", "label": "car"},
        ]},
    },
    {  # 3 gpt4_2312f94c: Galaxy S22 or Dell XPS 13 first
        "index": 3,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "phone acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "Samsung Galaxy S22"}},
            {"id": "L2", "otype": "time", "demand": "phone acquisition date", "cost": 2,
             "check": {"op": "interval", "pattern": "Samsung Galaxy S22.{0,180}February 20th",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
            {"id": "L3", "otype": "entity", "demand": "laptop acquired", "cost": 1,
             "check": {"op": "lookup", "pattern": "Dell XPS 13"}},
            {"id": "L4", "otype": "time", "demand": "laptop arrival date", "cost": 2,
             "check": {"op": "interval", "pattern": "Dell XPS 13.{0,220}arrived on February 25th",
                       "lo": "2023-02-01", "hi": "2023-02-28"}},
        ],
        "answer": {"op": "earlier", "candidates": [
            {"pattern": "Samsung Galaxy S22.{0,180}February 20th", "date": "(February 20th)", "label": "Samsung Galaxy S22"},
            {"pattern": "Dell XPS 13.{0,220}arrived on February 25th", "date": "arrived on (February 25th)", "label": "Dell XPS 13"},
        ]},
    },
    {  # 4 0bb5a684: days before team meeting since workshop
        "index": 4,
        "tree": {"op": "AND", "children": [
            {"leaf": "L1"}, {"leaf": "L2"}, {"leaf": "L3"}, {"leaf": "L4"},
        ]},
        "leaves": [
            {"id": "L1", "otype": "entity", "demand": "workshop attended", "cost": 1,
             "check": {"op": "lookup", "pattern": "Effective Communication in the Workplace"}},
            {"id": "L2", "otype": "time", "demand": "workshop date", "cost": 2,
             "check": {"op": "interval", "pattern": "Effective Communication in the Workplace.{0,80}January 10th",
                       "lo": "2023-01-01", "hi": "2023-01-31"}},
            {"id": "L3", "otype": "entity", "demand": "team meeting scheduled", "cost": 1,
             "check": {"op": "lookup", "pattern": "team meeting on January 17th"}},
            {"id": "L4", "otype": "aggregate", "demand": "day difference", "cost": 2,
             "check": {"op": "delta", "patterns": [
                 "Effective Communication in the Workplace.{0,80}January 10th",
                 "team meeting on January 17th"], "eq": 7}},
        ],
        "answer": {"op": "delta_days", "patterns": [
            "Effective Communication in the Workplace.{0,80}January 10th",
            "team meeting on January 17th"]},
    },
]
