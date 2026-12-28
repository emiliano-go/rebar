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
