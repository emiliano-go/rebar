"""Follow-up questions read against the turns before them."""
from organ.graph import big_loop as B
from organ.graph.context import meanings

EARLIER = [("Who commands the Meridian Star?", "Ana Ruiz commands the Meridian Star.")]


def test_a_pronoun_takes_what_the_last_turn_named():
    assert meanings("How heavy is it?", EARLIER)[0] == "How heavy is the Meridian Star?"
    assert meanings("Where does she live?", EARLIER)[0] == "Where does Ana Ruiz live?"      # she: the answer


def test_and_what_about_repeats_the_question_for_another_thing():
    assert meanings("And the Blue Heron?", EARLIER) == ["Who commands the Blue Heron?"]


def test_a_question_that_names_its_subject_is_left_alone():
    assert meanings("How heavy is the Blue Heron?", EARLIER) == []
    assert meanings("delete it", EARLIER) == []
    assert meanings("How heavy is it?", []) == []


def test_the_loop_tries_readings_until_one_is_answered():
    def docs(part, state):
        return B.Obs("done", "1990") if part == "When was Ana Ruiz born?" else B.Obs("missing", "nothing")

    res = B.run("When was she born?", [B.Move("docs", docs)],
                readings=lambda part: meanings(part, EARLIER))
    assert res.status == "done" and res.text == "1990"
