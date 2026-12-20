"""Hand-written obligation specs, batch 9 (preference rows 200-207)."""

SPECS = [
    {  # 200 8a2466db: video editing resources
        "index": 200,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "stated editing tool", "cost": 2,
             "check": {"op": "preference", "rule": "Adobe Premiere Pro, which I enjoy to use",
                       "scope": ["video editing", "editing"]}},
            {"id": "L2", "otype": "attribute", "demand": "question asks editing", "cost": 1,
             "check": {"op": "lookup", "pattern": "video editing"}},
        ],
        "answer": {"op": "value_of", "pattern": "enjoy to use", "value": "(Adobe Premiere Pro)"},
    },
    {  # 201 06878be2: photography accessories
        "index": 201,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "camera body preference", "cost": 2,
             "check": {"op": "preference", "rule": "Sony A7R IV",
                       "scope": ["camera", "photography", "accessories"]}},
            {"id": "L2", "otype": "attribute", "demand": "flash chosen", "cost": 1,
             "check": {"op": "lookup", "pattern": "Godox V1"}},
        ],
        "answer": {"op": "value_of", "pattern": "compatible with my",
                   "value": "(Sony A7R IV)"},
    },
    {  # 202 75832dbd: publications and conferences
        "index": 202,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "field preference", "cost": 2,
             "check": {"op": "preference", "rule": "working in the field",
                       "scope": ["publications", "conferences", "research", "papers"]}},
            {"id": "L2", "otype": "attribute", "demand": "field named", "cost": 1,
             "check": {"op": "lookup", "pattern": "medical image analysis"}},
        ],
        "answer": {"op": "value_of", "pattern": "deep learning for",
                   "value": "(medical image analysis)"},
    },
    {  # 204 35a27287: cultural events
        "index": 204,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "language preference", "cost": 2,
             "check": {"op": "preference", "rule": "podcasts in French|French and Spanish",
                       "scope": ["cultural events", "language", "events"]}},
            {"id": "L2", "otype": "attribute", "demand": "language exchange interest", "cost": 1,
             "check": {"op": "lookup", "pattern": "language exchange events"}},
        ],
        "answer": {"op": "value_of", "pattern": "idiomatic expressions and colloquialisms in",
                   "value": "(French and Spanish)"},
    },
    {  # 206 195a1a1b: evening activities
        "index": 206,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "wind-down preference", "cost": 2,
             "check": {"op": "preference", "rule": "winding down by 9:30 pm",
                       "scope": ["evening", "activities", "later part of the day"]}},
            {"id": "L2", "otype": "attribute", "demand": "evening routine exists", "cost": 1,
             "check": {"op": "lookup", "pattern": "later part of the day"}},
        ],
        "answer": {"op": "value_of", "pattern": "winding down by",
                   "value": "(9:30 pm)"},
    },
    {  # 207 afdc33df: kitchen cleaning tips
        "index": 207,
        "tree": {"op": "AND", "children": [{"leaf": "L1"}, {"leaf": "L2"}]},
        "leaves": [
            {"id": "L1", "otype": "preference", "demand": "kitchen context", "cost": 2,
             "check": {"op": "preference", "rule": "kitchen|granite countertop|slow cooker",
                       "scope": ["kitchen", "clean"]}},
            {"id": "L2", "otype": "attribute", "demand": "cleaning context", "cost": 1,
             "check": {"op": "lookup", "pattern": "clean it|organizing my kitchen"}},
        ],
        "answer": {"op": "value_of", "pattern": "non-dairy yogurt",
                   "value": "(non-dairy yogurt)"},
    },
]
