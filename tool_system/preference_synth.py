#!/usr/bin/env python3
"""Synthetic preference dialogues with planted profiles and rubric golds.

These are written from ordinary everyday domains, not from any benchmark:
each case plants a few preference/constraint/activity facts in normal user
turns, adds distractor and assistant turns, asks a recommendation question,
and writes the rubric from the planted facts in the usual
"would prefer / would not prefer" shape. They exist so the miner, selector,
planner and composer can be developed and measured on data whose profile is
known before a held-out slice is touched.

The generator is deliberately small and seeded by nothing: the same cases
every run, so a gate that passes stays comparable.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SyntheticCase:
    case_id: str
    turns: list                      # [{"role": ..., "content": ...}]
    question: str
    rubric: str
    planted: list = field(default_factory=list)   # [(kind, value, polar)]


def _rubric(positives, negatives=(), constraints=()):
    parts = []
    for v in positives:
        parts.append("The user would prefer responses that take into account "
                     "%s." % v)
    for v in constraints:
        parts.append("The user would also appreciate suggestions that "
                     "respect %s." % v)
    for v in negatives:
        parts.append("They might not prefer %s." % v)
    return " ".join(parts)


def _turns(*lines):
    """'u: text' / 'a: text' lines -> turn dicts."""
    out = []
    for line in lines:
        role, _, text = line.partition(":")
        out.append({"role": {"u": "user", "a": "assistant"}[role.strip()],
                    "content": text.strip()})
    return out


CASES = [
    SyntheticCase(
        case_id="syn-beekeeping",
        turns=_turns(
            "u: I keep two hives on my roof and I'm trying to go treatment-free.",
            "a: Treatment-free beekeeping works best with locally adapted bees.",
            "u: I really don't like using oxalic acid, it feels harsh on the colony.",
            "u: My mentor swears by screened bottom boards for mite control.",
            "u: I only have about 20 minutes on weekdays for inspections.",
            "u: I've been reading Michael Bush and I like how practical he is.",
            "u: Also my neighbours are nervous about swarms, so I need to keep that in mind.",
        ),
        question="What should I try next for my hives?",
        rubric=_rubric(
            ["their treatment-free roof hives, their Michael Bush reading and "
             "their screened bottom board",
             ],
            ["oxalic-acid treatments"],
            ["their 20-minute weekday inspection limit and their neighbours' "
             "swarm worry"]),
        planted=[("preference", "treatment-free", 1),
                 ("dislike", "oxalic acid", -1),
                 ("possession", "screened bottom boards", 0),
                 ("constraint", "20 minutes on weekdays", 0),
                 ("constraint", "neighbours nervous about swarms", 0)],
    ),
    SyntheticCase(
        case_id="syn-climbing",
        turns=_turns(
            "u: I climb twice a week at an indoor bouldering gym in Austin.",
            "a: Bouldering is a great base for technique.",
            "u: I hate chalky holds and I avoid slab problems, they scare me.",
            "u: I've been working on my finger strength with a hangboard.",
            "u: My left shoulder has been tweaky, so I'm careful with overhead moves.",
            "u: I'm saving up for my own shoes, budget is maybe $120.",
            "u: I love outdoor trips but I only get one weekend a month.",
        ),
        question="How should I train or what gear should I get?",
        rubric=_rubric(
            ["their twice-weekly bouldering, their hangboard work and their "
             "shoe budget"],
            ["slab problems and chalk-heavy holds"],
            ["their tweaky left shoulder and their one weekend a month for "
             "outdoor trips"]),
        planted=[("activity", "bouldering twice a week", 0),
                 ("dislike", "slab problems", -1),
                 ("constraint", "left shoulder tweaky", 0),
                 ("constraint", "$120 shoe budget", 0),
                 ("preference", "outdoor trips", 1)],
    ),
    SyntheticCase(
        case_id="syn-3dprinting",
        turns=_turns(
            "u: I run a Prusa MK4 and print mostly functional parts in PETG.",
            "a: PETG is a good choice for parts that need to flex.",
            "u: I can't stand stringing, so I tune retraction a lot.",
            "u: I want to print a camera mount for my telescope next.",
            "u: My workspace is a closet, so fumes and noise matter.",
            "u: I've been using Orca Slicer and I like its calibration tools.",
        ),
        question="Any advice for my next print or upgrades?",
        rubric=_rubric(
            ["their Prusa MK4, PETG parts, telescope mount plan and Orca "
             "Slicer workflow"],
            ["prints that ignore stringing"],
            ["their closet workspace and its fume and noise limits"]),
        planted=[("possession", "Prusa MK4", 0),
                 ("dislike", "stringing", -1),
                 ("goal", "camera mount for telescope", 1),
                 ("constraint", "closet workspace, fumes and noise", 0),
                 ("preference", "Orca Slicer calibration", 1)],
    ),
    SyntheticCase(
        case_id="syn-language",
        turns=_turns(
            "u: I'm learning Japanese for a trip in spring and I'm around N4.",
            "a: N4 is a good base for travel conversation.",
            "u: I hate flashcard apps with streaks, they stress me out.",
            "u: I've been watching anime without subtitles and it's slowly helping.",
            "u: I only have 15 minutes on the train each morning to study.",
            "u: My listening is much weaker than my reading.",
            "u: I bought a grammar dictionary but it's too heavy to carry.",
        ),
        question="What resources or routine would you recommend for me?",
        rubric=_rubric(
            ["their N4 Japanese, their anime listening practice and their "
             "grammar dictionary"],
            ["flashcard apps that push streaks"],
            ["their 15-minute morning train study window and their weaker "
             "listening"]),
        planted=[("goal", "learn Japanese for spring trip", 1),
                 ("dislike", "streak flashcard apps", -1),
                 ("activity", "watching anime without subtitles", 0),
                 ("constraint", "15 minutes on the train", 0),
                 ("constraint", "listening weaker than reading", 0),
                 ("possession", "grammar dictionary", 0)],
    ),
    SyntheticCase(
        case_id="syn-dog",
        turns=_turns(
            "u: I adopted a rescue terrier mix named Pepper last month.",
            "a: Congratulations - rescue terriers are smart and busy.",
            "u: She's scared of skateboards and loud trucks.",
            "u: I've been doing short clicker sessions in the kitchen.",
            "u: I want to stop her pulling on the leash, it's the worst part.",
            "u: I can only train in the evening after work.",
            "u: I don't want to use a prong collar, ever.",
        ),
        question="How should I train her?",
        rubric=_rubric(
            ["their rescue terrier Pepper, their clicker sessions and their "
             "leash-pulling goal"],
            ["prong collars or punishment-based training"],
            ["their evening-only training time and Pepper's fear of "
             "skateboards and trucks"]),
        planted=[("possession", "rescue terrier Pepper", 0),
                 ("activity", "clicker sessions", 0),
                 ("goal", "stop leash pulling", 1),
                 ("constraint", "evening training only", 0),
                 ("dislike", "prong collar", -1)],
    ),
    SyntheticCase(
        case_id="syn-sewing",
        turns=_turns(
            "u: I sew mostly linen garments on a Janome machine.",
            "a: Linen rewards a walking foot.",
            "u: I'm planning a summer dress with a gathered skirt.",
            "u: I really dislike invisible zippers, they always pucker for me.",
            "u: My sister is getting married in June and I offered to alter her dress.",
            "u: I have a small cutting table, so big patterns are a pain.",
        ),
        question="What project or skills should I work on next?",
        rubric=_rubric(
            ["their linen sewing, their Janome machine and their planned "
             "summer dress"],
            ["invisible zippers"],
            ["their small cutting table and the June wedding alteration"]),
        planted=[("possession", "Janome machine", 0),
                 ("goal", "summer dress", 1),
                 ("dislike", "invisible zippers", -1),
                 ("activity", "altering a wedding dress", 0),
                 ("constraint", "small cutting table", 0)],
    ),
    SyntheticCase(
        case_id="syn-stargazing",
        turns=_turns(
            "u: I stargaze from my backyard with an 8-inch Dobsonian.",
            "a: Eight inches is plenty for galaxies under dark skies.",
            "u: I hate lugging it down the stairs, it's so heavy.",
            "u: I've been sketching what I see in a notebook.",
            "u: I want to try astrophotography but my mount doesn't track.",
            "u: Light pollution is bad here, the street lamp is right overhead.",
            "u: I have maybe $300 to spend this year.",
        ),
        question="What should I do or buy next for astronomy?",
        rubric=_rubric(
            ["their 8-inch Dobsonian, their sketches and their "
             "astrophotography goal"],
            ["gear that ignores their non-tracking mount"],
            ["their $300 budget and the overhead street lamp"]),
        planted=[("possession", "8-inch Dobsonian", 0),
                 ("activity", "sketching observations", 0),
                 ("goal", "astrophotography", 1),
                 ("constraint", "$300 budget", 0),
                 ("constraint", "light pollution, street lamp", 0)],
    ),
    SyntheticCase(
        case_id="syn-coffee-change",
        turns=_turns(
            "u: I used to love dark roast coffee, but lately it gives me heartburn.",
            "a: Acid and roast level can both matter for that.",
            "u: So now I've switched to light roast pour-over and I actually prefer it.",
            "u: I grind with a Timemore hand grinder every morning.",
            "u: I don't do milk anymore, I drink it black.",
            "u: I'm on my feet all day at the bakery, so I need it before 6 am.",
        ),
        question="What coffee gear or beans would you suggest?",
        rubric=_rubric(
            ["their switch to light-roast pour-over, their Timemore grinder "
             "and black coffee",
             ],
            ["dark roast and milk drinks"],
            ["their early bakery mornings"]),
        planted=[("dislike", "dark roast", -1),
                 ("preference", "light roast pour-over", 1),
                 ("possession", "Timemore hand grinder", 0),
                 ("dislike", "milk in coffee", -1),
                 ("constraint", "before 6 am", 0)],
    ),
]


def all_cases():
    return list(CASES)
