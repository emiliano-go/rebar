"""Which words of a request give a value, lists included."""
from training.understand.call_data import locate


def words(value, text):
    at = locate(value, text)
    return at and text[at[0]:at[1]]


def test_a_list_is_the_words_from_its_first_item_to_its_last():
    assert words([1, 2, 3], "analyse floors 1, 2, and 3 of G456") == "1, 2, and 3"
    assert words(["red", "dark blue"], "paint it red and dark blue please") == "red and dark blue"
    assert words([4, 5], "take 4 of these, then rows 4 and 5") == "4 and 5"
    assert words("[7, 8]", "between [7, 8] only") == "7, 8"


def test_items_that_do_not_stand_together_are_not_a_list():
    assert words(["oslo", "rome"], "fly from oslo on monday to rome") is None
    assert words([], "nothing") is None
    assert words([[1, 2], [3, 4]], "[[1, 2], [3, 4]]") is None


def test_a_single_value():
    assert words(1500, "about 1,500 people") == "1,500"
    assert words(5, "gate 15") is None
