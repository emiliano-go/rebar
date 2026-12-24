"""Unit battery for the dialogue-recall organelle (organ/consumer/dialogue_recall).

The archive is a conversation: a follow-up points at an earlier
user->assistant exchange, not just at a topic.  These checks cover the
exchange index, ask-clause ranking, structured recall extraction (table cell,
count, section items, ratio, phone, handle, chapter, name), and the end-to-end
recall_answer path on small synthetic transcripts.  No benchmark row is used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import dialogue_recall as D          # noqa: E402
from organ.consumer import consumer_episodic as E        # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def turn(speaker, text, date="2023/05/01 (Mon) 10:00", file="s000.md",
         session="s0"):
    return {"rank": 0, "file": file, "session": session, "speaker": speaker,
            "date": E._date_key(date), "date_text": date, "text": text}


# ---- ask clause vs topic preamble ----------------------------------------
q = ("I was going through our previous conversation about DIY home decor "
     "projects using recycled materials. Can you remind me what sealant you "
     "recommended for the newspaper flower vase?")
check("_ask_text: topic preamble dropped",
      D._ask_text(q).lower().startswith("what sealant"), True)
check("_ask_text: how long survives",
      "how long" in D._ask_text("I wanted to confirm - how long did you say "
                                "I should leave it on for?"), True)

# ---- exchange index ------------------------------------------------------
turns = [
    turn("user", "Can you recommend Italian restaurants in Rome?"),
    turn("assistant", "1. Roscioli - a deli near Campo dei Fiori."),
    turn("user", "Which one is best for a romantic dinner?"),
    turn("assistant", "For a romantic dinner I recommend Roscioli."),
    turn("user", "Thanks!"),
]
pairs = D.build_pairs(turns)
check("build_pairs: one pair per assistant turn", len(pairs), 2)
check("build_pairs: nearest preceding user",
      pairs[1]["user"]["text"], "Which one is best for a romantic dinner?")
check("build_pairs: does not cross sessions",
      D.build_pairs([turn("user", "one", session="a"),
                     turn("assistant", "two", session="b")])[0]["user"],
      None)

ranked = D.rank_pairs(
    "Can you remind me what color the Plesiosaur was in the dinosaur book?",
    [{"index": 1, "user": turn("user", "Tell me about dinosaurs."),
      "assistant": turn("assistant", "Dinosaurs were large reptiles."),
      "file": "s000.md", "session": "s0", "date": None},
     {"index": 3, "user": turn("user", "What is the Plesiosaur?"),
      "assistant": turn("assistant",
                        "The Plesiosaur had a blue scaly body."),
      "file": "s000.md", "session": "s0", "date": None}])
check("rank_pairs: rare referent exchange first",
      ranked[0]["assistant"]["text"], "The Plesiosaur had a blue scaly body.")

# ---- structured recall extraction ---------------------------------------
shift = ("| | 8 am - 4 pm (Day Shift) | 4 pm - 12 am |\n"
         "| --- | --- | --- |\n"
         "| Sunday | Admon | Magdy |\n"
         "| Monday | Ehab | Sara |")
qt = E._qterms("What was the rotation for Admon on a Sunday?")
check("_table_answer: entity in row -> column header",
      D._table_answer("What was the rotation for Admon on a Sunday?", shift,
                      list(qt)), "8 am - 4 pm (Day Shift)")

check("_count_answer: parenthetical count",
      D._count_answer("How many mummies will the party face?",
                      "* Mummies (4):\n+ Armor Class: 11",
                      list(E._qterms("How many mummies will the party face?"))),
      "4")
check("_ratio_answer: ratio",
      D._ratio_answer("What ratio did you recommend?",
                      "Mix it with a carrier oil in a 1:10 ratio."), "1:10")
check("_handle_answer: unescaped instagram handle",
      D._handle_answer("What is the designer's Instagram handle?",
                       "Jessica Poole (@jessica\\_poole\\_jewellery)"), "@jessica_poole_jewellery")
check("_phone_answer: phone line",
      D._phone_answer("What is the tourism board phone number?",
                      "Phone: +49 (0) 62 32 / 14 23 - 0 Email: x@y.z"),
      "+49 (0) 62 32 / 14 23 - 0")

section = ("CITGO operates three refineries.\n\n"
           "1. Lake Charles Refinery:\n"
           "* Atmospheric distillation: first step.\n"
           "* Fluid catalytic cracking (FCC): breaks heavy fractions.\n"
           "* Alkylation: combines smaller molecules.\n"
           "* Hydrotreating: removes impurities.\n"
           "1. Lemont Refinery:\n"
           "* Delayed coking: another process.")
qs = ("What kind of processes are used at the Lake Charles Refinery?")
terms = D._content_terms(D._ask_text(qs))
check("_section_items: bullets under named heading",
      D._section_items(qs, section, terms),
      "Atmospheric distillation, Fluid catalytic cracking (FCC), Alkylation, "
      "and Hydrotreating")

check("_chapter_answer: which chapter",
      D._chapter_answer("Which chapter of the second part discusses vocal "
                        "prayer and meditation?",
                        [(5.0, 'In Chapter 4 of Book 1, titled "Vocal Prayer '
                               'and Meditation," he discusses it.', 0)]),
      'Chapter 4 of Book 1, titled "Vocal Prayer and Meditation"')
check("_chapter_answer: 'book' in a colour question is not a chapter ask",
      D._chapter_answer("What color was the Plesiosaur in the book?",
                        [(5.0, 'Chapter 3: The Plesiosaur.', 0)]), None)

# ---- list-item labels vs an attribute of the item -----------------------
sealant = ("2. Newspaper Flower Vase - Roll up strips of newspaper to create "
           "a vase. Seal the vase with Mod Podge or another sealant to make "
           "it water-resistant.")
qseal = ("Can you remind me what sealant you recommended for the newspaper "
         "flower vase?")
terms = D._content_terms(D._ask_text(qseal))
units = D._units_score(qseal, sealant, terms)
check("_label_ok: attribute question rejects project label",
      D._label_ok(qseal, units[0][1], D._item_label(units[0][1]), terms), False)
check("_focus_answer: sealant phrase",
      D._focus_answer(qseal, units), "Mod Podge or another sealant")
qveja = "Can you remind me of the brand that uses wild rubber from the Amazon?"
veja = "5. Veja - This French brand produces sneakers using wild rubber."
terms = D._content_terms(D._ask_text(qveja))
check("_item_label: brand label",
      D._item_label(veja), "Veja")
check("_label_ok: name/referent question accepts label",
      D._label_ok(qveja, veja, "Veja", terms), True)

check("_name_answer: copula name",
      D._name_answer("What was the name of that hiking trail?",
                     [(9.0, "One of the best trails is the GR-90.", 0)]),
      "GR-90")

# ---- end-to-end recall on a synthetic conversation -----------------------
conv = [
    turn("user", "Give me a children's book about dinosaurs."),
    turn("assistant", "Chapter 3: The Swimming Plesiosaur. The Plesiosaur has "
                      "a blue scaly body."),
    turn("user", "What restaurants serve Nasi Goreng in Bandung?"),
    turn("assistant", "1. Miss Bee Providore: serves a great Nasi Goreng."),
]
r = D.recall_answer("I'm going back to our previous conversation about the "
                    "children's book on dinosaurs. Can you remind me what "
                    "color was the scaly body of the Plesiosaur?", conv)
check("recall_answer: follows the topic exchange", r[0], "answer")
check("recall_answer: extracts the color", r[1].lower(), "blue")
r2 = D.recall_answer("I'm checking our previous chat about the shift rotation "
                     "sheet. Can you remind me what was the rotation for "
                     "Admon on a Sunday?",
                     conv + [turn("user", "shift rotation sheet for GM"),
                             turn("assistant", shift)])
check("recall_answer: table cell through the exchange", r2[1],
      "8 am - 4 pm (Day Shift)")
check("recall_answer: ordinary question is not hijacked",
      D.recall_answer("What is the capital of France?", conv), None)
check("is_recall_question: follow-up", D.is_recall_question(
    "Can you remind me of the restaurant you recommended?"), True)
check("is_recall_question: plain fact",
      D.is_recall_question("What is the capital of France?"), False)

print("dialogue_recall_test: %s" % ("FAILED %d" % fail if fail else "all ok"))
sys.exit(1 if fail else 0)
