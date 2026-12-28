import datetime

from organ.internal.fact_recall import Statement
from organ.internal.think import solve

TODAY = datetime.date(2026, 12, 27)
SAID = ("Ana's birthday is 12 April 1990", "My birthday is 3 March 2001",
        "my dog Rex was born on 2 June 2020", "I moved to Leeds on 5 January 2025",
        "I started my job on 1 February 2023", "the rent is due on 1 February 2027",
        "My salary is 30,000 pounds", "Tom's salary is 40000 pounds")
STORE = [Statement(f"stmt_{i}", t) for i, t in enumerate(SAID, 1)]


def ask(question):
    got = solve(question, STORE, TODAY)
    return got and got.text.split("\n")[0]


def test_ages_across_people():
    assert ask("who is older, Ana or me?").startswith("Older: Ana, by 10 years")
    assert ask("how much older is Ana than me?").startswith("Ana: older than me by 10 years")
    assert ask("who is the youngest?").startswith("Youngest of the 3 I know: Rex")
    assert ask("how old was Ana when Rex was born?") == "Ana: 30 at the time."
    assert ask("how old was I when I moved to Leeds?") == "You: 23 at the time."


def test_time_between_and_since_events():
    assert ask("how long have I lived in Leeds?").startswith("1 year, 11 months")
    assert ask("how many days until the rent is due?").startswith("36 days")
    assert ask("how many months between I started my job and I moved to Leeds?").startswith(
        "23 months")
    assert ask("did I move to Leeds after I started my job?").startswith("Yes")


def test_amounts():
    assert ask("how much more does Tom's salary than my salary?").startswith(
        "Tom's salary: 10,000 pounds more")
    assert ask("what is the total of my salary and Tom's salary?") == "70,000 pounds."


def test_the_steps_quote_what_was_said():
    got = solve("how much older is Ana than me?", STORE, TODAY)
    assert len(got.steps) == 2 and "12 April 1990" in got.steps[0]
    assert got.sources == ["memory:stmt_1", "memory:stmt_2"]


def test_a_missing_part_is_named_and_a_stranger_question_is_left_alone():
    assert ask("how much older is Ana than Bob?") == (
        "I don't know Bob yet. Tell me and I can work it out.")
    assert ask("how long until the election?") is None
    assert ask("who is older, Zeus or Hera?") is None
    assert ask("how much older is the universe than the earth?") is None


def test_two_values_are_reported_not_chosen():
    store = STORE + [Statement("stmt_9", "Ana's birthday is 13 April 1990")]
    got = solve("who is older, Ana or me?", store, TODAY)
    assert got.status == "ambiguous" and "13 April" in got.text
