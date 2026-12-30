from organ.graph.act import act, answer_to, apply
from organ.graph.understand import Request, Tool

SHOP = Tool("shopping", "Items to buy.", {"item": "keyword", "qty": "number"},
            ("create", "edit", "delete", "query", "total"))


class Store:
    def __init__(self):
        self.rows = [{"id": 1, "item": "oat milk", "qty": 2}, {"id": 2, "item": "eggs", "qty": 6}]
        self.log = []

    def _read(self, tool):
        return list(self.rows)

    def do_create(self, tool, fields):
        self.log.append(("create", fields))

    def do_edit(self, tool, record, changes):
        self.log.append(("edit", record["id"], changes))
        return record

    def do_delete(self, tool, record):
        self.log.append(("delete", record["id"]))
        return True


def request(action, **values):
    return Request("shopping", action, values, sure=0.99, text="x")


def test_nothing_changes_before_yes():
    store = Store()
    for req in (request("create", item="bread"), request("delete", item="eggs"),
                request("edit", item="eggs", qty="12")):
        got = act(store, req, SHOP)
        assert got.status == "confirm" and not store.log
        apply(store, got.pending)
        assert store.log.pop()[0] == req.action


def test_lookup_and_total_run_at_once():
    store = Store()
    assert "oat milk" in act(store, request("query"), SHOP).text
    assert "8" in act(store, request("total"), SHOP).text


def test_it_asks_instead_of_guessing():
    store = Store()
    store.rows.append({"id": 3, "item": "soy milk", "qty": 1})
    assert act(store, request("delete", item="milk"), SHOP).status == "ask"
    assert act(store, request("create", item="tea", qty="some"), SHOP).status == "ask"
    assert act(store, request("delete"), SHOP).status == "ask" and not store.log


def test_yes_and_no():
    assert answer_to("yes!") is True and answer_to("no.") is False
    assert answer_to("yes and add milk") is None


def test_a_known_addition_is_saved_at_once_and_a_bare_one_is_left_to_others():
    store = Store()
    assert act(store, request("create", item="bread"), SHOP, save=True).status == "done"
    assert store.log == [("create", {"item": "bread"})]
    spend = Tool("expenses", "Money spent.", {"item": "keyword", "amount": "money"}, ("create",))
    got = act(store, Request("expenses", "create", {"item": "taxi"}, sure=0.99, text="x"), spend, save=True)
    assert got.status == "unsure" and len(store.log) == 1


def test_a_change_or_removal_still_waits_for_a_yes():
    store = Store()
    assert act(store, request("delete", item="eggs"), SHOP, save=True).status == "confirm" and not store.log


def test_a_record_named_in_the_words_is_found_without_a_slot():
    store = Store()
    req = Request("shopping", "query", {}, sure=0.99, text="how many eggs do i need")
    said = act(store, req, SHOP).text
    assert "eggs" in said and "oat milk" not in said


def test_many_go_only_after_one_yes_to_the_list():
    from organ.graph.act import SHOWN, clear
    store = Store()
    store.rows.append({"id": 3, "item": "oatcakes", "qty": 1})
    got = clear(store, request("delete"), SHOP, every=True)
    assert got.status == "confirm" and not store.log
    assert all(r["item"] in got.text for r in store.rows) and "3" in got.text
    apply(store, got.pending)
    assert store.log == [("delete", 1), ("delete", 2), ("delete", 3)]
    some = clear(store, request("delete", item="oat"), SHOP, every=False)       # not the oatcakes
    assert [r["id"] for r in some.pending.records] == [1]
    assert clear(store, request("delete"), SHOP, every=False).status == "ask"   # which ones was not read
    store.rows = [{"id": n, "item": "thing %d" % n, "qty": 1} for n in range(SHOWN + 5)]
    long = clear(store, request("delete"), SHOP, every=True)
    assert "17" in long.text and "5 more" in long.text and len(long.pending.records) == SHOWN + 5


def test_a_removal_that_fails_half_way_is_an_error():
    import pytest

    from organ.graph.act import clear
    store = Store()
    pending = clear(store, request("delete"), SHOP, every=True).pending
    store.do_delete = lambda tool, record: record["id"] == 1
    with pytest.raises(RuntimeError):
        apply(store, pending)
