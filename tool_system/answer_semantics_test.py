"""The semantic answer surface: the value a question asked for, in its form.

Every check is synthetic and gold-blind: the rules are statements about
interrogatives, units and number surfaces ("a currency amount carries its
symbol and grouping", "a duration asked in weeks is answered in weeks"), so
the battery asserts them on made-up strings, never on a benchmark row or an
expected answer.  It also asserts the negative space: an answer that already
has the asked shape, a range, and a number the question did not ask about
survive unchanged.
"""
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from core_py import answer_semantics as S  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def real(name, value, question, want):
    check(name, S.realize(value, question), want)


# ---- numbers spelled out ------------------------------------------------
check("a cardinal parses", S.words_to_number("twenty-five"), 25)
check("a scale parses", S.words_to_number("one hundred and five"), 105)
check("a compound parses", S.words_to_number("two thousand three"), 2003)
check("not a number", S.words_to_number("twentyish"), None)
check("a cardinal spells", S.number_to_words(42), "forty-two")
check("a scale spells", S.number_to_words(105), "one hundred five")
check("a round trip", S.words_to_number(S.number_to_words(1998)), 1998)

# ---- units -------------------------------------------------------------
check("days to weeks when exact", S.convert(14, "days", "weeks"), 2)
check("weeks to days", S.convert(2, "weeks", "days"), 14)
check("a rounded duration is refused", S.convert(13, "days", "weeks"), None)
check("months do not become days", S.convert(2, "months", "days"), None)
check("years are twelve months", S.convert(2, "years", "months"), 24)
check("different dimensions do not convert",
      S.convert(2, "hours", "dollars"), None)
check("a unit agrees in number", S.measure(1, "day"), "1 day")
check("a plural unit", S.measure(2, "day"), "2 days")
check("a decimal measure", S.measure(1.5, "hours"), "1.5 hours")

# ---- money and percent -------------------------------------------------
check("a dollar word becomes a symbol",
      S.canonical_form("5850 dollars"), "$5,850")
check("a bare amount is grouped", S.canonical_form("$5850"), "$5,850")
check("a currency code becomes a symbol",
      S.canonical_form("USD 25000"), "$25,000")
check("an amount already written is unchanged",
      S.canonical_form("$2,500"), "$2,500")
check("a weight in pounds is not money",
      S.canonical_form("10 pounds"), "10 pounds")
check("sterling is money",
      S.canonical_form("10 pounds sterling"), "£10")
check("a percentage gets its sign",
      S.canonical_form("20 percent"), "20%")
check("a percentage already written is unchanged",
      S.canonical_form("20%"), "20%")
check("a computational aside is not the value",
      S.canonical_form("$750 (sum of 500 + 250)"), "$750")

# ---- the question's shape ----------------------------------------------
check("a money question", S.question_shape("How much did I pay?")["kind"],
      "money")
check("a count question", S.question_shape("How many bikes do I own?")["kind"],
      "count")
check("a duration question", S.question_shape("How long was the trip?")["kind"],
      "duration")
check("a date question", S.question_shape("When did I move?")["kind"],
      "date")
check("a weekday question",
      S.question_shape("What day of the week is the class?")["kind"],
      "weekday")
check("a name question", S.question_shape("Who taught the class?")["kind"],
      "name")
check("a place question", S.question_shape("Where does she live?")["kind"],
      "place")
check("a yes/no question", S.question_shape("Did I buy the lens?")["kind"],
      "yesno")
check("the asked unit", S.question_shape("How many weeks ago was that?")["unit"],
      "week")

# ---- realisation -------------------------------------------------------
real("a handle is the handle",
     "Jessica Poole (@jessica_poole_jewellery)",
     "What is the Instagram handle?", "@jessica_poole_jewellery")
real("a place drops its leading verb", "stay on Oahu",
     "Where am I planning to stay?", "Oahu")
real("a place drops a trailing time adverb", "Denver soon",
     "Where does my sister live?", "Denver")
real("a place name is not cut", "the music shop on Main St",
     "Where did I get my guitar serviced?", "the music shop on Main St")
real("a short duration keeps its qualifier", "45 minutes each way",
     "How long is my commute?", "45 minutes each way")
real("a short duration keeps its tense", "4 months ago",
     "How many months ago was that?", "4 months ago")
real("a range is not one of its ends", "10-12 hours",
     "How many hours do I work?", "10-12 hours")
real("the asked unit is converted when exact", "14 days",
     "How many weeks did it take?", "2 weeks")
real("a unit the question did not ask stays", "12 days",
     "How many weeks did it take?", "12 days")
real("a sentence is cut to the amount it carries",
     "I paid $1,240 for the mugs in total", "How much did the mugs cost?",
     "$1,240")
real("a count is read from the paragraph that states it",
     "Another study published in the journal Music and Medicine involved "
     "38 subjects", "How many subjects were in the study?", "38 subjects")
real("a short count with a range is untouched", "10-12 hours",
     "How many hours do I work?", "10-12 hours")
real("a paragraph without the asked kind is kept",
     "The s000.md does not include a runnable example for that.",
     "How many pages was the book?", "The s000.md does not include a "
     "runnable example for that.")
real("an unknown question leaves the answer alone", "two weeks",
     "Tell me about the trip", "two weeks")
real("a possessive the question used is echoed as 'the'",
     "receiving their new phone case",
     "Which event happened first, the narrator losing their phone charger "
     "or the narrator receiving their new phone case?",
     "receiving the new phone case")
real("a possessive the question did not use is content",
     "the dog is my neighbour", "Where is the cat?",
     "the dog is my neighbour")

# ---- idempotence and shape ---------------------------------------------
for text, question in (
        ("5850 dollars", "How much did I raise?"),
        ("stay on Oahu", "Where am I staying?"),
        ("Jessica Poole (@jessica_poole_jewellery)",
         "What is the Instagram handle?"),
        ("14 days", "How many weeks did it take?"),
        ("The s000.md does not include a runnable example for that.",
         "How many pages was the book?")):
    once = S.realize(text, question)
    check("realisation is idempotent: %s" % text[:32],
          S.realize(once, question), once)
check("non-strings pass through", S.realize(None, "where?"), None)
check("empty stays empty", S.realize("", "where?"), "")

# ---- it stays a general renderer ----------------------------------------
params = list(inspect.signature(S.realize).parameters)
check("realize takes value, question, evidence", params,
      ["value", "question", "evidence"])

print("ANSWER-SEMANTICS-TEST-DONE %s" % ("PASS" if not fail else "FAIL"))
sys.exit(1 if fail else 0)
