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
