import pytest

from organ.graph import call_head
from organ.graph.words_value import convert

pytestmark = pytest.mark.skipif(not (call_head.FOLDER / "model.safetensors").is_file(), reason="call head not exported")


def test_words_become_the_schema_type():
    assert convert("5 units", {"type": "integer"}) == (True, 5)
    assert convert("1,250.5", {"type": "number"}) == (True, 1250.5)
    assert convert("Celsius", {"type": "string", "enum": ["celsius", "kelvin"]}) == (True, "celsius")
    assert convert("apples, pears and figs", {"type": "array", "items": {"type": "string"}}) == (True, ["apples", "pears", "figs"])
    assert convert("a few", {"type": "integer"}) == (False, None)


def test_a_value_not_said_is_never_invented():
    tool = {"name": "book_table", "description": "Book a restaurant table", "parameters": {
        "type": "object", "properties": {"guests": {"type": "integer"}}, "required": ["guests"]}}
    assert call_head.calls("thanks, that was lovely", [tool]) == []
    for name, args in call_head.calls("book a table please", [tool]):
        assert False, f"called {name} with {args} though no number was said"
