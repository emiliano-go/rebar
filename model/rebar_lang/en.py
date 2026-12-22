"""English: the shipped pack, and the one every measurement in this repo used.

Each name below answers one question: which phrases make a sentence ask for this
answer shape. Substring markers are ordinary words or word pairs; re_patterns are
anchored where the original classifier anchored them, so moving the words here
does not move the behaviour.
"""

# A named document, not a topic: the question wants a file back.
DOC = ("find the document", "which file", "talks about")

# A claim to hold against the archive rather than a thing to look up.
VERIFY = ("supported", "which of these", "is it true")

DIFF = ("changed between", "difference between")
EXPIRE = ("expire",)

# Time first, before any content word, because "when is the plumber charge?"
# is asking for a date and used to be answered with the price.
DATE = ("when", "what date")

# Money owns its own interrogatives. SUM narrows it to an aggregate.
MONEY = ("how much", "charge", "cost", "spend")
SUM = ("total",)

NAME = ("name of",)

# The second date arm: a time word that is not an interrogative, plus the nouns
# that name an appointment without anyone saying "when".
DATE_AGAIN = ("when", "appointment", "meeting", "date")

# A year question is a date question whatever verb carries it ("what year did
# the Normans arrive"): the wanted value is a time, not a topic.
YEAR = (r"\bwhat\s+year\b", r"\bwhich\s+year\b", r"\bin\s+what\s+year\b")

# Counting owns "how many/often" ahead of money: "how many years did I pay"
# asks for a number of years, not for an amount.
COUNT = (r"^\s*how\s+many\b", r"^\s*how\s+often\b", r"\bnumber\s+of\b")

# Place questions beyond a leading "where": the interrogative can hide after
# a preposition ("in what city", "at which university").
WHERE = (r"^\s*where\b",
         r"\b(?:in|at|on|to|from|near)\s+what\s+"
         r"(?:city|country|state|province|region|town|place|county|"
         r"university|college|school|continent)\b",
         r"\bwhat\s+(?:city|country|state|province|region|town|county)\b",
         r"\bwhich\s+(?:city|country|state|province|region|town|county)\b")

# Person questions: the shape is a name, whether or not "is/are" follows.
PERSON = (r"^\s*who\b", r"^\s*whom\b", r"\bwhose\b")

# The open interrogatives. Last: every specialised shape above owns its own
# words first, so only a question nothing else claimed lands here - and a
# question that nothing claimed is still a question about the document, not
# an unknown type.
OPEN = (r"^\s*what\b", r"^\s*which\b", r"^\s*why\b")

# A noun that names a deliverable outranks a definition lookup, since "draft the
# architecture" asks for a drawing and a whatis answer would hand back a fragment.
DIAGRAM_NOUN = (r"\barchitect\w*\b", r"\bblueprints?\b")
DIAGRAM_LATE = (r"\b(?:diagram|timeline|visuali[sz]e|flowchart)\b",
                r"\b(?:chart|graph)\b")
DRAW = r"\s*draw\b"

# A question about how something works: the answer shape is an explanation
# with ordered structure, not a definition. Kept to explicit process frames so
# "explain rule 116" stays a definition request.
PROCESS = (r"\bhow\s+(?:does|do|did|is|are|was|were)\b.{0,80}?"
           r"\b(?:work|works|working|happen|happens|flow|flows|run|runs|"
           r"process|processed)\b",
           r"\bexplain\s+how\b",
           r"\bdescribe\s+how\b",
           r"\bexplain\b.{0,60}\b(?:flow|process|pipeline|lifecycle|"
           r"steps?|sequence|timeline|works?)\b",
           r"\bwalk\s+me\s+through\b",
           r"\bstep\s+by\s+step\b",
           r"\bwhat\s+happens\s+(?:when|during|after|if|to)\b",
           r"\bprocess\s+(?:of|for)\b")

# The definition lookup, last: every specialised shape above owns its
# interrogatives, so only unmatched questions land here. "Where is X" belongs in
# this list because over a personal archive the sentence that names a thing is
# the sentence that says where it is.
WHATIS = (r"\s*(?:what|who)\s+(?:is|are)\b",
          r"\s*where\s+(?:is|are|was|were)\b",
          r"\s*(?:explain|describe)\b",
          r"\s*tell\s+me\s+(?:more\s+)?about\b")
