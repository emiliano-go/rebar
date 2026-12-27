from organ.internal.carry import carry
from organ.internal.looks import Found


def fake(sentences):
    def reader(question, text, top=8):
        words = set(question.lower().replace("?", "").replace(":", "").split())
        scored = [Found(s, text.index(s), float(len(words & set(s.lower().rstrip(".").split()))))
                  for s in sentences]
        return sorted(scored, key=lambda f: -f.score)[:top]
    return reader


def test_a_later_statement_replaces_an_earlier_one():
    lines = ["Marta has desk 4.", "Lunch is at noon.", "Marta has desk 9 now."]
    got = carry("which desk has Marta?", " ".join(lines), reader=fake(lines))
    assert got.found.text == "Marta has desk 9 now."
    assert [f.text for f in got.replaced] == ["Marta has desk 4."]


def test_a_new_name_is_followed():
    lines = ["The manager of Sam is Priya.", "Priya sits in room 12."]
    got = carry("which room does the manager of Sam sit in?", " ".join(lines), reader=fake(lines))
    assert [f.text for f in got.chain] == lines
