"""Answer shapes: the asked kind, and a value rewritten into the asked written form."""
from organ.consumer import answer_shape as A

TIME = "What time is it? Return in the format of HH:MM AM/PM (e.g. 01:30 AM)."


def test_times_are_rewritten():
    assert A.shaped(TIME, "I stop coffee after 3 PM.") == "03:00 PM"
    assert A.shaped(TIME, "I wake up around 6:30 in the morning.") == "06:30 AM"
    assert A.shaped(TIME, "Lunch is at noon.") == "12:00 PM"


def test_the_clause_about_the_question_wins_between_two_times():
    q = "What time is the daycare pickup? HH:MM AM/PM"
    assert A.shaped(q, "Daycare: Drop-off at 8 AM, pick-up at 5 PM.") == "05:00 PM"


def test_two_times_with_nothing_to_tell_them_apart_give_none():
    assert A.shaped(TIME, "Either 8 AM, or 9 AM.") is None


def test_a_list_is_sorted_as_asked():
    q = "List the three factors in alphabetical order."
    got = A.shaped(q, "It comes down to three things: discipline, adaptability, and relationships.")
    assert got == "Adaptability, Discipline, Relationships"


def test_kind_and_holds():
    assert A.kind("How many seats are there?") == "number"
    assert A.kind("When is the review?") == "date"
    assert A.kind("Who runs it?") is None
    assert not A.holds("number", "The room is booked.")
    assert A.holds(None, "anything")


def test_format_instructions_are_stripped_from_what_is_searched():
    q = "When will I pick up my bakery order? Return the time in the format HH:MM AM/PM (e.g. 01:30 AM)."
    assert A.strip_format(q) == "When will I pick up my bakery order?"
    q = "What three things matter most to me? List them in alphabetical order as 'a, b, c'."
    assert A.strip_format(q) == "What three things matter most to me?"


def test_a_question_with_nothing_but_a_format_keeps_its_text():
    assert A.strip_format("HH:MM AM/PM") == "HH:MM AM/PM"
    assert A.strip_format("Where is my passport?") == "Where is my passport?"


def test_stripping_keeps_the_format_for_the_shaper():
    q = "When do I run? Return the time in the format HH:MM AM/PM (e.g. 01:30 AM)."
    assert A.kind(q) == "time"
    assert A.shaped(q, "I run at 7 in the morning.") == "07:00 AM"


def test_served_episodic_answer_is_written_in_the_named_form():
    from organ.consumer import episodic_ledger as E
    q = "When do I run? Return the time in the format HH:MM AM/PM (e.g. 01:30 AM)."
    assert E._shape_value(q, "I run at 7 in the morning") == "07:00 AM"
    assert E._shape_value(q, "no clock here") == "no clock here"
    q = "What are my values? List them in alphabetical order as 'a, b, c'."
    assert E._shape_value(q, "Honesty, Courage and Rigor") == "Courage, Honesty, Rigor"
