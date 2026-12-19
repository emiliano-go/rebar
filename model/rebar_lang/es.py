"""Spanish: measured, complete for classification, still not shipped.

These are the markers that used to sit inline in qtype next to the English ones.
Moving them here keeps the work without claiming it: a language pack nobody
measured is a claim, not a feature.

Measured on 08/12/26 by `lang_test.py` over a sixteen-question battery, folded
the way the answer path folds a question before classifying it: an English
install reads the shape of none of them, and this pack reads all sixteen. Three
of the shapes were empty lists and one verb was missing until that measurement,
so the pack was not merely unshipped, it was incomplete - verify, diff and
expire claimed nothing at all, and "explicame" fell through to no shape.

What keeps it out of SHIPPED is no longer classification. The answer prose, the
abstain reasons, the date parser's month names and the sixteen record tools'
declared vocabulary all speak English, so a Spanish question would be read
correctly and answered in English. That is a smaller gap than "unmeasured" and a
worse one to ship, because it looks like support.

Every marker here is lowercase and unaccented on purpose: `_fold` strips accents
from the question before it is classified, so "qué documento" arrives as "que
documento" and one marker covers both spellings.
"""

# A named document, not a topic: the question wants a file back.
DOC = ("cual documento", "que documento", "cual archivo",
       "habla de", "hablan de")

# A claim to hold against the archive rather than a thing to look up.
VERIFY = ("es cierto", "es verdad", "cual de estos", "respaldad")

DIFF = ("cambio entre", "cambiaron entre", "diferencia entre")
EXPIRE = ("vence", "vencimiento", "caduca")

# Time first, before any content word, because "cuando es el cargo del plomero"
# is asking for a date and would otherwise be answered with the price.
DATE = ("cuando", "que fecha")

# Money owns its own interrogatives. SUM narrows it to an aggregate.
MONEY = ("cuanto", "cuanta", "cuantos", "cuantas", "cuesta", "gaste")
SUM = ("total",)

NAME = ("el nombre de", "quien", "quienes")

# The second date arm: a time word that is not an interrogative, plus the nouns
# that name an appointment without anyone saying "cuando".
DATE_AGAIN = ("cuando", "cita", "reunion", "fecha")

# A noun that names a deliverable outranks a definition lookup, since "dibujame
# la arquitectura" asks for a drawing and a whatis answer would hand back a
# fragment.
DIAGRAM_NOUN = (r"\barquitect\w*\b", r"\bplanos?\b")
DIAGRAM_LATE = (r"\b(?:diagrama|linea\s+de\s+tiempo|visualiza|flujo)\b",
                r"\b(?:grafico|grafica)\b")
DRAW = r"\s*(?:dibuja|dibujame)\b"

# A question about how something works: the answer shape is an explanation
# with ordered structure, not a definition.
PROCESS = (r"\bcomo\s+(?:funciona|funcionan|trabaja|trabajan|ocurre|pasa)\b",
           r"\bexplica\s+como\b",
           r"\bexplica\b.{0,60}\b(?:flujo|proceso|pasos?|secuencia|linea\s+de\s+tiempo)\b",
           r"\bpaso\s+a\s+paso\b",
           r"\bque\s+pasa\s+(?:cuando|durante|si)\b",
           r"\bproceso\s+(?:de|para)\b")

# The definition lookup, last: every specialised shape above owns its
# interrogatives, so only unmatched questions land here. "Donde esta X" belongs
# in this list because over a personal archive the sentence that names a thing
# is the sentence that says where it is.
WHATIS = (r"\s*(?:que|quien(?:es)?)\s+(?:es|son)\b",
          r"\s*donde\s+(?:esta|estan)\b",
          r"\s*como\s+se\b",
          r"\s*(?:explica|explicame|describe|describeme)\b",
          r"\s*cuentame\s+(?:mas\s+)?sobre\b")
