from organ.graph.understand import NONE, Request, Tool, resolve

SHOP = Tool("shopping", "Items to buy.", {"item": "keyword"}, ("create", "delete", "query"))


def test_it_points_at_the_newest_mention_of_that_tool():
    got = resolve(Request("shopping", "delete", {"item": "it"}, 0.9, "delete it"), SHOP,
                  [("shopping", "milk"), ("books", "Dune"), ("shopping", "eggs")])
    assert got.values == {"item": "eggs"} and got.referred == "item" and got.confirm


def test_pointing_at_nothing_asks():
    got = resolve(Request("shopping", "delete", {}, 0.9, "remove that"), SHOP, [])
    assert got.ask and "item" not in got.values


def test_a_named_value_is_left_alone():
    got = resolve(Request("shopping", "delete", {"item": "milk"}, 0.9, "delete that milk"), SHOP,
                  [("shopping", "eggs")])
    assert got.values == {"item": "milk"} and not got.referred
    assert not Request(NONE, "", sure=0.1).ask


class _Slots:
    """A head that picks the first option and the slots it is given."""

    def __init__(self, action, **slots):
        self.action, self.slots = action, slots

    def scores(self, texts, options):
        import numpy as np
        return np.array([9.0 if self.action in o or o.startswith("diary") else 0.0 for o in options])

    def spans(self, questions, requests):
        import numpy as np
        n = len(requests[0]) + 2
        start, end = np.zeros((len(questions), n)), np.zeros((len(questions), n))
        for i, q in enumerate(questions):
            value = next((v for k, v in self.slots.items() if k in q), "")
            if value:
                a = requests[0].index(value) + 1
                start[i, a] = end[i, a] = 9
                self.at = (a, len(value))
        offsets = [[(0, 0)] + [(j, j + self._len(questions[i])) for j in range(n - 1)] for i in range(len(questions))]
        return start, end, offsets, None

    def _len(self, q):
        return len(next((v for k, v in self.slots.items() if k in q), " "))


def _read(text, action="add", **slots):
    from datetime import datetime, timezone
    from organ.graph.understand import Tool, understand
    diary = Tool("diary", "diary", {"title": "keyword", "date": "date", "time": "time"}, ("create", "query"))
    return understand(_Slots(action, **slots), text, [diary], datetime(2026, 5, 6, 10, tzinfo=timezone.utc),
                      actions=("create",) if action == "add" else ("query",))


def test_a_time_is_read_with_the_word_before_it():
    assert _read("water the ferns in 3 hours", time="3 hours").when["time"] == "13:00:00"


def test_what_the_slots_missed_is_read_from_the_message():
    got = _read("choir practice tomorrow at 7pm", title="choir practice")
    assert got.when == {"date": "2026-05-07", "time": "19:00:00"}


def test_an_unclear_hour_offers_both():
    assert _read("choir at 7", time="7").choices["time"] == ("7am", "7pm")


def test_a_period_is_a_range_in_a_lookup():
    got = _read("what is on next week", action="look", date="next week")
    assert (got.when["date"], got.until["date"]) == ("2026-05-11", "2026-05-17")


def test_what_repeats_is_not_saved_where_it_cannot_repeat():
    assert _read("choir on thursdays at 7pm", title="choir").ask


def test_a_timer_is_that_long_from_now():
    assert _read("set a timer for 10 minutes", time="10 minutes").when["time"] == "10:10:00"
