"""Unit checks for the general LongMemEval mechanisms (no benchmark rows).

Each check uses a synthetic sentence/question pair and asserts the general
rule, never a dataset id, a gold answer or a corpus table.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import consumer_episodic as E          # noqa: E402
from organ.consumer import consumer_aggregate as A         # noqa: E402
from organ.consumer import memory_answer as MA             # noqa: E402
from organ.consumer import episodic_scoring as S           # noqa: E402
from organ.consumer import episodic_extract as X           # noqa: E402
from organ import fused_answer as FA                       # noqa: E402
from organ.consumer import event_organ as EO              # noqa: E402
from organ.consumer.ingest import session_markdown         # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-58s got %r want %r" % (name, got, want))
    else:
        print("ok   %-58s %r" % (name, got))


# -- answer extraction: fragments, full noun phrase, place, duration --------

_q = "Which pair of shoes did I clean last month?"
_s = ("I remember I cleaned my white Adidas sneakers last month, which I'd "
      "been meaning to do for weeks.")
_terms = E._qterms(_q)
check("named: pronoun/contraction rejected",
      S._named_answer(_s, _terms), "Adidas")
check("extract: full noun phrase over bare name",
      E._extract(_s, _q, E._qtype(_q), _terms),
      "white Adidas sneakers")

_q = "Where do I initially keep my old sneakers?"
_s = ("By the way, I need to take care of my old sneakers, I've been keeping "
      "them under my bed for storage, and they're starting to smell.")
_terms = E._qterms(_q)
check("place: spatial phrase not the infinitive",
      E._extract(_s, _q, E._qtype(_q), _terms), "under my bed")

_q = "Where did Rachel move to after her recent relocation?"
_s = "My friend Rachel actually just moved back to the suburbs again."
_terms = E._qterms(_q)
check("place: direction preposition not part of the place",
      E._extract(_s, _q, E._qtype(_q), _terms), "the suburbs")

# -- answer shape: duration/frequency/ratio/level/who ----------------------
check("want: how much time is duration",
      S._want("How much time do I dedicate to coding exercises each day?"),
      "duration")
check("want: how much screen time is duration",
      S._want("How much screen time have I been averaging per day?"),
      "duration")
check("duration: frequency qualifier not echoed",
      E._extract("I practice guitar for 30 minutes daily.",
                 "How much time do I practice guitar every day?", "what",
                 E._qterms("How much time do I practice guitar every day?")),
      "30 minutes")
check("duration: approximation kept on word number",
      E._extract("Over a year of uncertainty was really tough.",
                 "How long did I wait for the decision?", "duration",
                 E._qterms("How long did I wait for the decision?")),
      "over a year")
check("frequency: how often",
      E._extract("I see Dr. Smith every week, and she helps.",
                 "How often do I see my therapist, Dr. Smith?", "count",
                 E._qterms("How often do I see my therapist, Dr. Smith?")),
      "every week")
check("ratio: colon ratio",
      E._extract("Use a 3:1 gin-to-vermouth ratio.",
                 "What is my preferred gin-to-vermouth ratio?", "what",
                 E._qterms("What is my preferred gin-to-vermouth ratio?")),
      "3:1")
check("level: attribute + number",
      E._extract("I reached level 100 in the game.",
                 "What was my previous Apex Legends level?", "what",
                 E._qterms("What was my previous Apex Legends level?")),
      "level 100")
check("who: from a person phrase",
      E._extract("I got the mixer as a gift from my sister last month.",
                 "Who gave me the mixer?", "who",
                 E._qterms("Who gave me the mixer?")), "my sister")
check("long alternatives: trailing purpose clause",
      E._alternatives("Which event did I participate in first, the volleyball "
                      "league or the charity 5K run to raise money for the "
                      "local hospital?"),
      ["volleyball league", "charity 5K run to raise money for the local hospital"])

# -- temporal prior: "first" reverses recency ------------------------------
_turns = [
    {"rank": 0, "file": "s0", "session": "s0", "speaker": "user",
     "date": (2023, 1, 1), "text": "I first visited the museum in January.",
     "rank": 0, "_recency": 0.0},
    {"rank": 1, "file": "s1", "session": "s1", "speaker": "user",
     "date": (2023, 6, 1), "text": "I visited the museum again in June.",
     "rank": 1, "_recency": 1.0},
]
_sc, _ = E._ranked_sentences(_turns, "Which museum visit happened first?",
                             "choice", E._qterms("Which museum visit happened first?"))
check("recency prior: first prefers the older turn",
      _sc[0][2]["session"], "s0")

# -- place companion / date cleanup in surface realization -----------------
from core_py.answer_semantics import realize                  # noqa: E402
check("realize: companion phrase drops",
      realize("Paris with my family", "Where did I go on my trip?"), "Paris")
check("realize: event date drops from place",
      realize("Xfinity Center on June 15th - what a night",
              "Where did I attend the concert?"), "Xfinity Center")
check("realize: place under my bed kept",
      realize("under my bed for storage",
              "Where do I keep my old sneakers?"), "under my bed")

# -- aggregate count: named event in a session is not also unnamed ---------
_qturn = [
    {"session": "s0", "speaker": "user", "date": (2023, 1, 1),
     "file": "s0", "rank": 0,
     "text": "My cousin Rachel's wedding was lovely."},
    {"session": "s1", "speaker": "user", "date": (2023, 2, 1),
     "file": "s1", "rank": 1,
     "text": "I went to a friend's wedding last weekend."},
]
_terms = A._stems("How many weddings did I attend?")
_idf = A._idf(_qturn, _terms)
check("count: named and unnamed in one session not double counted",
      A.count_answer("How many weddings did I attend?", _qturn, _terms,
                     _idf, "count", None), "2")

# -- fused answer unit: frequency day is not the answer's unit ------------
check("fused: frequency day does not force day unit",
      FA.unit_mismatch("How much time do I practice every day?",
                       "30 minutes"), ())
check("fused: asked unit still enforced",
      FA.unit_mismatch("How many hours did I practice?", "2 days"),
      ("hour", "day"))

# -- memory reader: missing named subject is not a paraphrase --------------
_doc = ("## 00 User\n\nI have a cat named Luna. She is fluffy.\n")
check("memory: missing hamster not answered with cat",
      MA.memory_span("What is the name of my hamster?", _doc), None)


# -- whole-archive event organ ---------------------------------------------
_doc = session_markdown(
    "s0", "2023/05/01 (Mon) 10:00",
    [{"role": "user",
      "content": "I got a new silver necklace at the flea market."},
     {"role": "user",
      "content": "I inherited an antique music box from my aunt."}],
).decode("latin-1")
_turns = EO.turns_from_doc(_doc)
check("event organ: doc turns are dated 3-tuples",
      _turns[0]["date"], (2023, 5, 1))
check("event organ: verb-object events extracted",
      [(e["verb"], e["object"]) for e in EO.extract_events(_turns)],
      [("got", "silver necklace"), ("inherited", "antique music box")])
check("event organ: distinct event count",
      EO.count_events("How many antique items did I inherit or acquire?",
                      _turns), "2")
_doc2 = session_markdown(
    "s0", "2023/05/01 (Mon) 10:00",
    [{"role": "user", "content": "I bought bike lights for $40."},
     {"role": "user", "content": "I paid $145 for a bike helmet."}],
).decode("latin-1")
check("event organ: missing named subject blocks aggregate",
      EO.aggregate_for_doc("How many days before I bought my iPad did I "
                           "attend the market?",
                           "I bought an iPhone and attended the market."),
      None)
check("event organ: whole-archive money sum",
      EO.aggregate_for_doc(
          "How much total money have I spent on bike expenses?", _doc2,
          today=(2023, 5, 30)), "$185")
check("event organ: duration formatted in asked unit",
      FA.expected_type("How many hours did I spend?"), "duration")
check("aggregate format: hours from days",
      A._fmt(0.625, "duration", "How many hours did I spend?"), "15 hours")
check("aggregate format: thousands separator",
      A._fmt(12000, "number", "What is the total number of people?"),
      "12,000")

print("FAILED %d" % fail if fail else "ALL OK")
sys.exit(1 if fail else 0)
