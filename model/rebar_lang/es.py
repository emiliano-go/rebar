"""Spanish: deferred, and deliberately not shipped.

These are the markers that used to sit inline in qtype next to the English ones.
Moving them here keeps the work without claiming it: nothing in this repo has
measured them against a Spanish corpus, and the answer prose, abstain reasons and
date parser are still English, so a Spanish pack would classify questions in
Spanish and answer them in English.

When there is a Spanish corpus to measure against, add "es" to SHIPPED and run
the same gates the English pack runs. Until then `REBAR_LANG=es` refuses and says
why, which is the honest state of it.
"""

DOC = ("cual documento", "que documento", "habla de", "hablan de")

DATE = ("cuando", "que fecha")
DATE_AGAIN = ("cuando", "cita", "reunion", "fecha")

MONEY = ("cuanto", "cuanta", "cuantos", "cuantas")
SUM = ("total",)

NAME = ("el nombre de", "quien", "quienes")

VERIFY = ()
DIFF = ()
EXPIRE = ()

DIAGRAM_NOUN = ()
DIAGRAM_LATE = ()
DRAW = r"\s*(?:dibuja|dibujame)\b"

WHATIS = (r"\s*(?:que|quien(?:es)?)\s+(?:es|son)\b",
          r"\s*donde\s+(?:esta|estan)\b",
          r"\s*como\s+se\b")
