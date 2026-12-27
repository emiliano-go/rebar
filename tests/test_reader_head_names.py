from model.reader_heads import _named


def fact(attribute, vtype="date", entity="user"):
    return {"entity": entity, "attribute": attribute, "vtype": vtype}


def test_a_birthday_is_the_birth_date_the_age_rule_reads():
    assert _named("x", [fact("birthday", entity="ana")])[0]["attribute"] == "birth_date"
    assert _named("I was born on 3 May", [fact("born")])[0]["attribute"] == "birth_date"
    # "my dog Rex was born" must not become the speaker's birth date
    assert _named("my dog Rex was born on 3 May", [fact("born")])[0]["attribute"] == "born"


def test_a_place_and_a_date_of_one_event_are_two_attributes():
    got = _named("x", [fact("moved to", "text"), fact("moved to")])
    assert [f["attribute"] for f in got] == ["moved to", "moved to date"]
