from organ.internal import goals


def test_split_into_parts():
    text = "Cancel the order Harbor, then tell me its total and send Ana the date of that order."
    assert goals.split(text) == ["Cancel the order Harbor", "tell me its total",
                                 "send Ana the date of that order"]
    assert goals.split("add milk") == ["add milk"]


def test_changing_actions_need_to_be_asked_for():
    ask = "show me the files in my folder"
    for tool in ("rm", "rmdir", "delete_file", "post_tweet", "send_message", "pay_invoice"):
        assert not goals.asked_for(tool, ask), tool
    assert goals.asked_for("ls", ask)
    assert goals.asked_for("rm", "please remove the old report")
    assert goals.asked_for("send_message", "let Ana know the total")
    assert goals.asked_for("cancel_order", "cancel order 12")
    assert not goals.asked_for("cancelOrder", "what is in order 12")
